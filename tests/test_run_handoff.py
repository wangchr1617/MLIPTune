"""Portable, externally authenticated Runs and one-stage-at-a-time execution."""
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
from ase.build import bulk

import mlip_tune as api
from matris_workflow.manifest import digest, geometry, load, save, write_geometry
from matris_workflow.oracles import vasp
from matris_workflow.recipes import periodic
import test_adaptive_campaign
import test_vasp_oracle


class HandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.demo = api.make_example(self.root / "demo", recipe="periodic")
        self.run = api.Run.initialize(self.demo, self.root / "run")

    def transfer(self, run, tag, *, stage, index=1, spent=0, remaining=2, **options):
        directory = self.root / ("bundle-" + tag)
        result = api.archive_run(run, directory, run_id="experiment-1")
        self.assertEqual(result, load(directory / "run_manifest.json"))
        self.assertEqual(result["kind"], "mliptune_run")
        self.assertEqual(result["round"], index)
        self.assertEqual(result["stage"], stage)
        self.assertEqual(result["labels_spent"], spent)
        self.assertEqual(result["labels_remaining"], remaining)
        self.assertEqual(result["test_opened"], stage == "validate_export")
        self.assertEqual(result["archive_sha256"], digest(directory / "mliptune_run.tar.gz"))
        self.assertEqual(result["parent_archive_sha256"], getattr(self, "previous", None))
        restored = api.restore_run(directory, self.root / ("unpacked-" + tag),
                                   trusted_manifest_sha256=digest(directory / "run_manifest.json"),
                                   expected_run_id="experiment-1", expected_stage=stage, expected_round=index,
                                   expected_parent_archive_sha256=getattr(self, "previous", None), **options)
        self.previous = result["archive_sha256"]
        return restored

    def test_each_handoff_preserves_budget_and_validation_is_terminal(self):
        self.run.execute_stage("prepare")
        run = self.transfer(self.run, "a", stage="prepare")
        run.execute_stage("sample_select", reviewed_plan=run.root / "propose/report.json")
        run = self.transfer(run, "b", stage="sample_select")
        outputs = api.Run.replay_labels(run.root / "label-pack", self.root / "results")
        run.execute_stage("dft_label", results=outputs)
        run = self.transfer(run, "c", stage="dft_label", spent=2, remaining=0)
        run.execute_stage("finetune")
        run = self.transfer(run, "d", stage="finetune", spent=2, remaining=0)
        with self.assertRaisesRegex(ValueError, "evaluation_root"):
            run.validate()
        report = run.execute_stage("validate_export", evaluation_root=self.demo.parent)
        self.assertTrue(report["passed"])
        run = self.transfer(run, "e", stage="validate_export", spent=2, remaining=0)
        for stage in ("prepare", "sample_select", "dft_label", "finetune", "validate_export"):
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                run.execute_stage(stage)
        with self.assertRaises(ValueError):
            api.archive_run(run, self.root / "rebranded", run_id="experiment-2")
        self.assertTrue(run.summary()["evaluation"]["passed"])

    def test_partial_collection_resumes_without_double_spending(self):
        self.run.execute_stage("prepare")
        run = self.transfer(self.run, "start", stage="prepare")
        run.execute_stage("sample_select", reviewed_plan=run.root / "propose/report.json")
        run = self.transfer(run, "picked", stage="sample_select")
        outputs = api.Run.replay_labels(run.root / "label-pack", self.root / "results")
        missing = next(outputs.glob("*/output.log"))
        saved = missing.read_bytes()
        missing.unlink()
        self.assertTrue(run.execute_stage("dft_label", results=outputs)["pending"])
        run = self.transfer(run, "partial", stage="dft_label", spent=1, remaining=1)
        with self.assertRaises(ValueError):
            run.execute_stage("finetune")
        missing.write_bytes(saved)
        run.execute_stage("dft_label", results=outputs)
        run = self.transfer(run, "complete", stage="dft_label", spent=2, remaining=0)
        self.assertTrue(run.training_plan()["ready"])

    def test_wrong_or_self_declared_trust_wrong_lineage_and_resource_limits(self):
        directory = self.root / "bundle"
        api.archive_run(self.run, directory, run_id="test")
        trusted = digest(directory / "run_manifest.json")
        for invalid in (dict(trusted_manifest_sha256=None), dict(trusted_manifest_sha256="0"*64),
                        dict(expected_parent_archive_sha256="a"*64), dict(expected_round=2),
                        dict(expected_run_id="other"), dict(expected_stage="dft_label"),
                        dict(max_bytes=1), dict(max_files=1), dict(max_file_bytes=1)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                api.restore_run(directory, self.root / "bad", **(dict(trusted_manifest_sha256=trusted) | invalid))
            self.assertFalse((self.root / "bad").exists())
        with self.assertRaises(ValueError):
            api.restore_run(directory, self.root / "run", trusted_manifest_sha256=trusted)
        manifest = load(directory / "run_manifest.json")
        manifest.update(labels_remaining=200)
        save(directory / "run_manifest.json", manifest)
        with self.assertRaises(ValueError):
            api.restore_run(directory, self.root / "bad", trusted_manifest_sha256=digest(directory / "run_manifest.json"))

    def test_no_undeclared_credential_or_link_is_packaged(self):
        for name in ("POTCAR", ".env", "private.key"):
            path = self.run.root / name
            path.write_text("synthetic")
            with self.assertRaises(ValueError):
                api.archive_run(self.run, self.root / "out")
            path.unlink()
        path = self.run.root / "inputs" / "data" / "train-0.extxyz"
        sibling = self.root / "other"
        sibling.hardlink_to(path)
        with self.assertRaises(ValueError):
            api.archive_run(self.run, self.root / "out")
        sibling.unlink()
        path.rename(sibling)
        path.symlink_to(sibling)
        with self.assertRaises(ValueError):
            api.archive_run(self.run, self.root / "out")

    def test_unregistered_checkpoint_cannot_be_laundered_through_an_input_receipt(self):
        from matris_workflow.manifest import file_map

        inputs = self.run.root / "inputs"
        for name in ("upload.model", "upload.pth.tar", "extra.json"):
            extra = inputs / "data" / name
            extra.write_bytes(b"not in inventory")
            receipt = inputs / "receipt.json"
            save(receipt, load(receipt) | {"files": file_map(inputs)})
            with self.subTest(name=name), self.assertRaises(ValueError):
                api.archive_run(api.Run(self.run.root), self.root / ("bundle-" + name))
            extra.unlink()

    def test_reject_malformed_tar_even_with_matching_external_receipt(self):
        directory = self.root / "bundle"
        original = api.archive_run(self.run, directory)
        archive = directory / "mliptune_run.tar.gz"
        manifest = directory / "run_manifest.json"
        for invalid in ("../escape", "/absolute", "symlink", "hardlink", "duplicate", "different", "fifo"):
            item = dict(original["files"][0])
            if "/" in invalid:
                item["path"] = invalid
            header = tarfile.TarInfo(item["path"])
            header.type = {"symlink": tarfile.SYMTYPE, "hardlink": tarfile.LNKTYPE,
                           "fifo": tarfile.FIFOTYPE}.get(invalid, tarfile.REGTYPE)
            if header.type in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                header.linkname = "../outside"
            header.size = 1 if header.isreg() else 0
            content = b"x" if header.size else b""
            item.update(size=header.size, sha256=sha256(content).hexdigest())
            if invalid == "different":
                item["sha256"] = "1" * 64
            with tarfile.open(archive, "w:gz") as pack:
                pack.addfile(header, BytesIO(content))
                if invalid == "duplicate":
                    pack.addfile(header, BytesIO(content))
            save(manifest, dict(original, archive_sha256=digest(archive), files=[item]))
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                api.restore_run(directory, self.root / "bad", trusted_manifest_sha256=digest(manifest))
            self.assertFalse((self.root / "bad").exists())
            self.assertFalse((self.root / "escape").exists())

    def test_bootstrapped_committee_can_resume_only_from_registered_checkpoints(self):
        from matris_workflow.trust import model_source

        fixture = test_adaptive_campaign.AdaptiveCampaignTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.outcomes = [.14, .15, .16, .17]
        fixture.config.write_text(fixture.config.read_text() +
                                  "\n[training]\nensemble_seeds=[3,5]\nensemble_bootstrap=true\n"
                                  "[selection]\ntop_fraction=0.1\n")
        base = fixture.root / "start.pth.tar"
        with patch.dict(os.environ, {"MLIPTUNE_TRUSTED_MODEL_SHA256": digest(base)}):
            run = api.Run.initialize(fixture.config, fixture.root / "campaign")
            run.execute_stage("prepare", execute=True)
            run.execute_stage("sample_select", execute=True, reviewed_plan=run.root / "propose/report.json")
            for job in run._report("label-pack")["jobs"]:
                case = self.root / "results" / job["id"]
                case.mkdir(parents=True)
                for name in ("output.log", "exit-code", "input-hashes"):
                    (case / name).write_text("synthetic output")
            run.execute_stage("dft_label", results=self.root / "results")
            run.execute_stage("finetune", execute=True)
            run = self.transfer(run, "committee", stage="finetune", spent=1, remaining=1)
            run.execute_stage("sample_select", execute=True)
            current = Path(run.summary()["active_run"])
            run.execute_stage("sample_select", execute=True, reviewed_plan=current / "propose/report.json")
            run = self.transfer(run, "next", stage="sample_select", index=2, spent=1, remaining=1)
            active = api.Run(run.summary()["active_run"])
            members = active._report("select")["committee"]["members"]
            for i, member in enumerate(members, 1):
                path = active.root / "inputs" / "committee" / f"{i}.pth.tar"
                self.assertEqual(model_source(path)[1], member["sha256"])
                self.assertEqual(member["bootstrap_sha256"],
                                 run._report("train")["ensemble"]["members"][i-1]["bootstrap_sha256"])

    def test_two_rounds_no_implicit_advance_and_no_early_test(self):
        fixture = test_adaptive_campaign.AdaptiveCampaignTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        run = api.Run.initialize(fixture.config, fixture.root / "campaign")
        run.execute_stage("prepare", execute=True)
        run = self.transfer(run, "init", stage="prepare")
        for index in (1, 2):
            if index > 1:
                status = run.execute_stage("sample_select", execute=True)
                self.assertEqual(status["next"], "review_plan")
            active = Path(run.summary()["active_run"])
            run.execute_stage("sample_select", execute=True, reviewed_plan=active / "propose/report.json")
            run = self.transfer(run, f"pick{index}", stage="sample_select", index=index, spent=index-1, remaining=3-index)
            active = Path(run.summary()["active_run"])
            for job in load(active / "label-pack/report.json")["jobs"]:
                case = self.root / "output" / job["id"]
                case.mkdir(parents=True)
                for name in ("output.log", "exit-code", "input-hashes"):
                    (case / name).write_text("synthetic output")
            run.execute_stage("dft_label", results=self.root / "output")
            run = self.transfer(run, f"label{index}", stage="dft_label", index=index, spent=index, remaining=2-index)
            run.execute_stage("finetune", execute=True)
            self.assertEqual(run.summary()["round"], index)
            run = self.transfer(run, f"fit{index}", stage="finetune", index=index, spent=index, remaining=2-index)
            if index == 1:
                with self.assertRaises(ValueError):
                    run.execute_stage("validate_export", execute=True, evaluation_root=fixture.root)
                self.assertFalse((run.root / "validate").exists())
        self.assertEqual(run.summary()["stop_reason"], "development_target_reached")
        with self.assertRaises(ValueError):
            run.execute_stage("sample_select", execute=True)
        self.assertTrue(run.execute_stage("validate_export", execute=True, evaluation_root=fixture.root)["passed"])

    @unittest.skipUnless(os.environ.get("MLIPTUNE_MACE_WEIGHT"), "real MACE model required")
    def test_real_mace_with_synthetic_vasp_receipts_direct_fit_and_relocated_validation(self):
        # These documents exercise the VASP parser and never represent a DFT measurement.
        asset = self.root / "dummy"
        asset.write_text("Synthetic licensed asset stand-in, do not package")
        weight = Path(os.environ["MLIPTUNE_MACE_WEIGHT"])
        protocol = self.root / "protocol.json"
        spec = vasp.reference_protocol(dict(encut=450., kpoints=[2, 2, 2], stress=True), periodic)
        save(protocol, spec)
        labels, external = self.root / "opened", self.root / "external"
        labels.mkdir()
        external.mkdir()
        paths, seal = [], self.root / "seal.json"
        for i, offset in enumerate((.001, .002, .003, .004)):
            atoms = bulk("Si", "diamond", a=5.43)
            atoms.positions[0, 0] += offset
            atoms.new_array("atom_id", np.array([1, 2]))
            path = self.root / f"frame-{i}.extxyz"
            paths.append(path)
            write_geometry(path, atoms)
            stable = geometry(path)
            raw = ElementTree.tostring(test_vasp_oracle.xml_fixture(stable))
            label = vasp.parse_output(raw, stable, spec)
            label.update(reference_protocol=spec, asset_hashes={"POTCAR": digest(asset)})
            record = (external if i == 3 else labels) / f"record-{i}.json"
            save(record, label)
            if i == 3:
                save(seal, [dict(geometry_id=label["geometry_id"], label=record.name, label_sha256=digest(record))])
        with patch.dict(os.environ, {"MLIPTUNE_TRUSTED_MODEL_ROOT": str(weight.parent),
                                      "MLIPTUNE_TRUSTED_MODEL_SHA256": digest(weight)}):
            prepared = api.prepare_project(self.root / "imported", paths[:2], development=[paths[2]],
                                           evaluation=[paths[3]], evaluation_manifest=seal, sealed_evaluation=True,
                                           labels=labels, weights=weight, backend="mace", oracle="vasp",
                                           vasp_potcar=str(asset), reference_protocol=protocol, budget=2, device="cpu",
                                           profiles=["readout"], epochs=1, batch_size=2, stress_gate=.01,
                                           stress_weight=50., energy_weight=.1)
            config = Path(prepared["config"])
            checked = api.check_config(config)
            self.assertTrue(checked["passed"], checked["issues"])
            run = api.Run.initialize(config, self.root / "real")
            self.assertEqual(run.config["model"]["task"], "efs")
            self.assertEqual(run.config["training"]["energy_weight"], .1)
            self.assertEqual(run.config["training"]["stress_weight"], 50.)
            run.execute_stage("prepare", execute=True)
            run = self.transfer(run, "real1", stage="prepare")
            with self.assertRaises(ValueError):
                run.execute_stage("finetune", execute=True)
            run.execute_stage("finetune", reviewed_plan=run.root / "propose/report.json", execute=True)
            self.assertFalse((run.root / "sample").exists())
            self.assertFalse((run.root / "label-pack").exists())
            self.assertEqual(run.training_plan()["frames"], 2)
            run = self.transfer(run, "real2", stage="finetune")
            self.assertEqual(run.calculator().head, os.environ.get("MLIPTUNE_MACE_HEAD", "default"))
            self.assertTrue(run.execute_stage("validate_export", evaluation_root=external, execute=True)["passed"])
            self.assertFalse(any(p.name == "POTCAR" or p.name == "record-3.json" for p in run.root.rglob("*")))
            campaign = api.prepare_project(
                self.root / "iterative", [paths[0]], development=[paths[2]], evaluation=[paths[3]],
                labels=labels, evaluation_manifest=seal, sealed_evaluation=True, weights=weight,
                backend="mace", oracle="vasp", reference_protocol=protocol, vasp_potcar=asset,
                budget=2, device="cpu", profiles=["readout"], epochs=1, batch_size=2,
                stress_gate=.01, stress_weight=50., energy_weight=.1, ensemble_seeds=[3, 5],
                ensemble_bootstrap=True, committee_top_fraction=.2,
                sampling=dict(strategy="iterative_md", steps=3, rounds=2, min_rounds=2, total_label_budget=4,
                              sample_every=1, ensemble="npt", temperature_K=300., timestep_fs=.5))
            checked = api.check_config(campaign["config"])
            self.assertTrue(checked["passed"], checked["issues"])
            run = api.Run.initialize(campaign["config"], self.root / "md")
            self.assertEqual(run.config["selection"]["members"], [])
            self.assertEqual(run.config["selection"]["strategy"], "committee")
            plan = run.execute_stage("prepare", execute=True)
            result = run.execute_stage("sample_select", reviewed_plan=plan["proposal"], execute=True)
            self.assertEqual(result["next"], "dft_label")
            self.assertEqual(len(result["jobs"]), 2)
            self.assertEqual(run.config["sampling"]["ensemble"], "npt")
            self.assertFalse((run.root / "validate").exists())
