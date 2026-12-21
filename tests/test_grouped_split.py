"""Checks for independent source groups and immutable label provenance."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
import numpy as np

import mlip_tune as api
from matris_workflow import cp2k
from matris_workflow.manifest import load, save


class GroupedSplitTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.records = [
            dict(id="a", trajectory_id="u"),
            dict(id="b", trajectory_group="u", initial_structure_id="v"),
            dict(id="c", initial_structure_id="v", batch_id="w"),
            dict(id="d", batch_id="w"),
            dict(id="e", trajectory_id="e"),
            dict(id="f", trajectory_id="f"),
        ]

    def test_transitive_component_never_splits_or_falls_back_to_frames(self):
        for seed in (0, 1, 99):
            parts = api.grouped_split(self.records, seed=seed)
            self.assertEqual(parts, api.grouped_split(self.records[::-1], seed=seed))
            self.assertEqual(sorted(sum(parts.values(), [])), list("abcdef"))
            self.assertTrue(all(parts.values()))
            self.assertIn(list("abcd"), list(parts.values()))
        for rows in (self.records[:-1], self.records + [self.records[-1]],
                     self.records + [dict(id="g")], self.records + [dict(id="g", batch_id=True)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                api.grouped_split(rows)

    def write(self, name, offset, **metadata):
        atoms = bulk("Si", "diamond", a=5.43)
        atoms.positions[0, 0] += offset
        atoms.info.update(metadata)
        path = self.root / (name + ".extxyz")
        write(path, atoms)
        return path

    def test_per_frame_provenance_is_linear_and_late_source_overlap_still_fails(self):
        frames = []
        for i in range(12):
            atoms = bulk("Si", "diamond", a=5.43)
            atoms.positions[0, 0] += i * .01
            atoms.info["batch_id"] = f"origin-{i:02}"
            atoms.calc = SinglePointCalculator(atoms, energy=-2., forces=np.zeros((len(atoms), 3)))
            frames.append(atoms)
        source = self.root / "trajectory.extxyz"
        write(source, frames)
        train = api.prepare_project(self.root / "prepared", [source], valence={"Si": 4})
        inv = load(train["inventory"])
        self.assertEqual(len(inv["branches"][0]["split_groups"]), 12)
        self.assertEqual([row["split_groups"] for row in inv["replay"]],
                         [[["batch", f"origin-{i:02}"]] for i in range(12)])
        dev = self.write("dev", .32, batch_id="origin-11")
        with self.assertRaisesRegex(ValueError, "Cross-split"):
            api.prepare_project(self.root / "cross", [source], development=[dev], valence={"Si": 4})

    def test_prepare_accepts_an_explicit_cuda_index_in_api_and_cli(self):
        from test_v070_cli import invoke
        import tomllib
        seed = self.write("seed", .1)
        weight = self.root / "start.model"
        weight.write_bytes(b"not loaded")
        for asset in cp2k.ASSETS:
            (self.root / asset).write_text(asset)
        settings = dict(weights=weight, backend="mace", cp2k_assets=self.root, valence={"Si": 4})
        for name in ("cuda:", "cuda:-1", "cuda:1.2", "cuda:0:1", "cuda:+1", "cuda: 2", "cuda:01",
                     "cuda:１", "cpu:0", "gpu", None, 1):
            with self.subTest(device=name), self.assertRaises(ValueError):
                api.prepare_project(self.root / "bad", [seed], device=name, **settings)
        with self.assertRaises(ValueError):
            api.prepare_project(self.root / "replay", [seed], device="cuda:0")
        result = api.prepare_project(self.root / "indexed", [seed], device="cuda:0", **settings)
        self.assertEqual(tomllib.loads(Path(result["config"]).read_text())["model"]["device"], "cuda:0")
        output = self.root / "indexed-cli"
        code, _, err = invoke("prepare", "--trajectory", str(seed), "--weights", str(weight), "--backend", "mace",
                             "--cp2k-assets", str(self.root), "--valence", "Si=4", "--device", "cuda:12",
                             "--output", str(output))
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(tomllib.loads((output / "project.toml").read_text())["model"]["device"], "cuda:12")

    def test_unlabeled_development_frame_still_checks_group_identity(self):
        train = self.write("train", .1, batch_id="probe")
        dev = self.write("dev", .2, source_batch_id="probe")
        weight = self.root / "start.model"
        weight.write_bytes(b"not loaded")
        for asset in cp2k.ASSETS:
            (self.root / asset).write_text(asset)
        with self.assertRaisesRegex(ValueError, "Cross-split batch"):
            api.prepare_project(self.root / "prepared", [train], development=[dev], weights=weight, backend="mace",
                                cp2k_assets=self.root, valence={"Si": 4})

    def test_extxyz_and_explicit_inventory_keep_provenance_separate(self):
        train = self.write("a", .05, trajectory_id="t", initial_structure_id="start")
        dev = self.write("b", .15, initial_structure_id="start", batch_id="batch")
        held = self.write("c", .25, batch_id="batch")
        with self.assertRaisesRegex(ValueError, "Cross-split"):
            api.prepare_project(self.root / "bad", [train], development=[dev], evaluation=[held])
        dev = self.write("b", .15, batch_id="dev")
        prepared = api.prepare_project(self.root / "project", [train], development=[dev],
                                       evaluation=[held], valence={"Si": 4})
        inventory = load(prepared["inventory"])
        inventory["development"][0]["batch_id"] = "batch"
        save(prepared["inventory"], inventory)
        self.assertFalse(api.check_config(prepared["config"])["passed"])
        with self.assertRaisesRegex(ValueError, "Cross-split"):
            api.Run.initialize(prepared["config"], self.root / "run")

    def test_hardlinked_heldout_data_rejected_before_reading(self):
        config = api.make_example(self.root / "replay", recipe="periodic")
        inventory = load(config.parent / "inventory.json")
        (config.parent / "alias.json").hardlink_to(config.parent / inventory["evaluation"][0]["label"])
        inventory["development"][0]["label"] = "alias.json"
        save(config.parent / "inventory.json", inventory)
        with self.assertRaisesRegex(ValueError, "Independent label"):
            api.Run.initialize(config, self.root / "run")

    def test_bounded_training_and_iterative_sampling_options(self):
        train, other = self.write("a", .05), self.write("b", .15)
        weight = self.root / "dummy.model"
        weight.write_bytes(b"never deserialized")
        assets = self.root / "assets"
        assets.mkdir()
        for name in cp2k.ASSETS:
            (assets / name).write_text(name)
        options = dict(weights=weight, backend="mace", cp2k_assets=assets, valence={"Si": 4})
        md = dict(strategy="iterative_md", steps=5, sample_every=2, rounds=3, total_label_budget=7,
                  min_rounds=2, ensemble="npt", temperature_K=500., timestep_fs=.5)
        for invalid in (dict(profiles=["fake"]), dict(epochs=True), dict(batch_size=0), dict(energy_weight=-1.),
                        dict(stress_gate=.5), dict(stress_weight=.1), dict(device="gpu"),
                        dict(sampling=md | {"extra": "free-form"}), dict(sampling=md | {"min_rounds": 9}),
                        dict(sampling=md | {"steps": 0}), dict(sampling=md | {"adaptive": False}),
                        dict(ensemble_seeds=[1, 1]), dict(ensemble_bootstrap=True), dict(ensemble_seeds=[1]),
                        dict(committee_top_fraction=.1),
                        dict(sampling=md, ensemble_seeds=[1, 2], committee_top_fraction=1.5)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                api.prepare_project(self.root / "bad", [train], **options, **invalid)
            self.assertFalse((self.root / "bad").exists())
        project = api.prepare_project(self.root / "prepared", [train, other], **options, device="cuda",
                                      sampling=md, velocity_seed=34, batch_size=3, epochs=2, budget=4,
                                      ensemble_seeds=(1, 2), ensemble_bootstrap=True, committee_top_fraction=.2)
        import tomllib
        config = tomllib.loads(Path(project["config"]).read_text())
        self.assertEqual(config["model"]["device"], "cuda")
        self.assertEqual(config["training"], {"batch_size": 3, "epochs": 2, "ensemble_seeds": [1, 2],
                                              "ensemble_bootstrap": True})
        self.assertEqual(config["selection"], {"top_fraction": .2})
        self.assertEqual(config["sampling"]["total_label_budget"], 7)
        self.assertTrue(config["sampling"]["adaptive"])
        branches = load(project["inventory"])["branches"]
        self.assertEqual([branch["velocity_seed"] for branch in branches], [34, 35])
        self.assertTrue(all("seed" in branch and "windows" not in branch for branch in branches))

    def test_attestation_skips_named_external_labels_and_aliases_during_import(self):
        from matris_workflow.manifest import digest, geometry_id
        from matris_workflow.example import reference
        from ase.io import read

        train = self.write("train", .01)
        dev = self.write("dev", .03)
        held = self.write("held", .07)
        records = self.root / "labels"
        records.mkdir()
        secret = records / "sealed.json"
        secret.write_text("must never be parsed")
        (records / "alias.json").hardlink_to(secret)
        for path in (dev, held):
            atoms = read(path)
            atoms.new_array("atom_id", np.array([1, 2]))
            if path == held:
                save(self.root / "seal.json", [{"label": secret.name, "label_sha256": digest(secret),
                                                "geometry_id": geometry_id(atoms)}])
            else:
                save(records / "dev.json", reference(atoms))
        result = api.prepare_project(self.root / "clean", [train], development=[dev], evaluation=[held],
                                     labels=records, sealed_evaluation=True,
                                     evaluation_manifest=self.root / "seal.json", valence={"Si": 4})
        self.assertEqual(result["requires"], [])

    def test_real_embedded_results_cannot_be_rebranded_with_declared_protocol(self):
        source = self.write("seed", .05)
        atoms = bulk("Si", "diamond", a=5.43)
        atoms.calc = SinglePointCalculator(atoms, energy=-2., forces=np.zeros((len(atoms), 3)))
        write(source, atoms)
        base = self.root / "trusted.model"
        base.write_bytes(b"unread model")
        for name in cp2k.ASSETS:
            (self.root / name).write_bytes(name.encode())
        protocol = self.root / "protocol.json"
        save(protocol, dict(functional="PBE-D3(BJ)", periodic="XYZ"))
        with self.assertRaisesRegex(ValueError, "embedded"):
            api.prepare_project(self.root / "bad", [source], weights=base, backend="mace", cp2k_assets=self.root,
                                reference_protocol=protocol, valence={"Si": 4})
        with self.assertRaisesRegex(ValueError, "PBE-D3"):
            cp2k.reference_protocol({"functional": "PBE"}, periodic="XYZ")
