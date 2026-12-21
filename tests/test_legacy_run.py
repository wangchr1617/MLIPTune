"""Legacy v0.7 candidates are private, paired hardlinks, never archive members."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil
import unittest
from unittest.mock import patch

import mlip_tune as mt
from matris_workflow.manifest import digest, load, save


class LegacyRunTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        config = mt.make_example(self.root / "project", recipe="periodic")
        self.run = mt.Run.initialize(config, self.root / "original")
        self.run.advance()
        self.run.advance(reviewed_plan=self.run.root / "propose/report.json")
        self.train = self.run.root / "train"
        self.active = self.train / "candidate.json"
        self.winner = self.train / "candidates/synthetic-001.json"
        # v0.7.0 Run.train used os.link(winning_epoch_path, active_path).
        self.active.unlink()
        self.active.hardlink_to(self.winner)
        self.destination = self.root / "new"

    def files(self):
        return {str(p.relative_to(self.run.root)): (digest(p), p.stat().st_ino, p.stat().st_nlink)
                for p in self.run.root.rglob("*") if p.is_file()}

    def test_migration_through_an_aliased_temp_parent_preserves_canonical_paths(self):
        alias = self.root / "temp-alias"
        alias.symlink_to(self.root, target_is_directory=True)
        pin = mt.inspect_legacy_run(alias / "original")["inventory_sha256"]
        moved = mt.migrate_legacy_run(alias / "original", alias / "moved", trusted_inventory_sha256=pin)
        self.assertEqual(moved.root, self.root.resolve() / "moved")
        self.assertEqual(digest(moved.checkpoint_path()), digest(self.active))
        with self.assertRaises(mt.IntegrityError):
            mt.migrate_legacy_run(self.run.root, alias / "original/child", trusted_inventory_sha256=pin)

    def test_legacy_inspection_and_migration_are_non_destructive(self):
        before = self.files()
        inventory = mt.inspect_legacy_run(self.run.root)
        self.assertEqual(len(inventory["candidate_links"]), 1)
        self.assertEqual(inventory["files"]["train/candidate.json"], digest(self.active))
        with self.assertRaisesRegex(ValueError, "single-link"):
            mt.archive_run(self.run, self.root / "bad")
        # The standard archiver may create a lock, which does not affect the inventory.
        original = self.files()
        restored = mt.migrate_legacy_run(self.run.root, self.destination,
                                        trusted_inventory_sha256=inventory["inventory_sha256"])
        self.assertEqual(self.files(), original)
        self.assertEqual({k: v for k, v in original.items() if k in before}, before)
        self.assertEqual(restored.checkpoint_path().stat().st_nlink, 1)
        self.assertEqual(digest(restored.checkpoint_path()), digest(self.winner))
        self.assertEqual(digest(self.destination / "train/receipt.json"), digest(self.train / "receipt.json"))
        self.assertFalse((self.destination / "validate").exists())
        self.assertFalse(any((self.destination / "inputs/data" / row["label"]).exists()
                             for row in restored.inventory["evaluation"]))
        handoff = mt.archive_run(restored, self.root / "archive")
        self.assertEqual(handoff["stage"], "finetune")
        self.assertFalse(handoff["test_opened"])
        reopened = mt.restore_run(self.root / "archive", self.root / "restored",
                                  trusted_manifest_sha256=digest(self.root / "archive/run_manifest.json"))
        self.assertEqual(digest(reopened.checkpoint_path()), digest(self.winner))

    def test_terminal_result_needs_no_external_evaluation_and_cannot_reopen(self):
        self.run.validate()
        pin = mt.inspect_legacy_run(self.run.root)["inventory_sha256"]
        with patch.object(mt.Run, "_evaluation", side_effect=AssertionError("unexpected evaluation")):
            restored = mt.migrate_legacy_run(self.run.root, self.destination, trusted_inventory_sha256=pin)
            self.assertTrue(mt.archive_run(restored, self.root / "archive")["test_opened"])
            with self.assertRaisesRegex(ValueError, "terminal"):
                restored.execute_stage("validate_export", execute=True)

    def test_migration_refuses_links_outside_the_selected_pair(self):
        pin = mt.inspect_legacy_run(self.run.root)["inventory_sha256"]
        for target in (self.winner, self.train / "report.json"):
            other = self.root / "other"
            other.hardlink_to(target)
            with self.assertRaises(ValueError):
                mt.migrate_legacy_run(self.run.root, self.destination, trusted_inventory_sha256=pin)
            self.assertFalse(self.destination.exists())
            other.unlink()
        self.active.unlink()
        self.active.symlink_to(self.winner)
        with self.assertRaises(ValueError):
            mt.inspect_legacy_run(self.run.root)

    def test_wrong_alias_or_damaged_receipt_cannot_be_inspected_as_legacy(self):
        self.active.unlink()
        self.active.hardlink_to(self.train / "report.json")
        with self.assertRaises(ValueError):
            mt.inspect_legacy_run(self.run.root)
        self.active.unlink()
        self.active.hardlink_to(self.winner)
        receipt = load(self.train / "receipt.json")
        receipt["files"]["candidate.json"] = "f" * 64
        save(self.train / "receipt.json", receipt)
        with self.assertRaises(ValueError):
            mt.inspect_legacy_run(self.run.root)

    def test_missing_pin_changed_inputs_and_unsafe_destination_leave_no_migration(self):
        pin = mt.inspect_legacy_run(self.run.root)["inventory_sha256"]
        for invalid in (None, "", "f" * 64):
            with self.assertRaises(ValueError):
                mt.migrate_legacy_run(self.run.root, self.destination, trusted_inventory_sha256=invalid)
            self.assertFalse(self.destination.exists())
        for bad in (self.run.root, self.run.root / "nested", self.root / "project"):
            with self.assertRaises(ValueError):
                mt.migrate_legacy_run(self.run.root, bad, trusted_inventory_sha256=pin)
        (self.run.root / "inputs/config.json").write_text("{}")
        with self.assertRaises(ValueError):
            mt.migrate_legacy_run(self.run.root, self.destination, trusted_inventory_sha256=pin)
        self.assertFalse(self.destination.exists())

    def test_service_cannot_authorize_an_import_from_its_own_inventory(self):
        pin = mt.inspect_legacy_run(self.run.root)["inventory_sha256"]
        with patch.dict(os.environ, {"MLIPTUNE_TRUSTED_MODEL_SHA256": "a" * 64}):
            with self.assertRaises(ValueError):
                mt.migrate_legacy_run(self.run.root, self.destination, trusted_inventory_sha256=pin)
        self.assertFalse(self.destination.exists())

    def test_unmounted_evaluation_is_never_read_for_inspection(self):
        label = self.run.root / "inputs/data" / self.run.inventory["evaluation"][0]["label"]
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("must stay outside the Run")
        from matris_workflow import legacy_run

        def guarded(path, *args):
            self.assertNotEqual(path, label)
            return read_file(path, *args)

        read_file = legacy_run._read_file
        with patch.object(legacy_run, "_read_file", guarded), self.assertRaises(ValueError):
            mt.inspect_legacy_run(self.run.root)

    def test_missing_stage_dependency_fails_before_migration(self):
        receipt = load(self.train / "receipt.json")
        receipt["dependencies"].clear()
        save(self.train / "receipt.json", receipt)
        with self.assertRaises(ValueError):
            mt.inspect_legacy_run(self.run.root)

    def test_an_evaluated_checkpoint_cannot_be_reclassified_as_pending(self):
        self.assertTrue(self.run.validate()["passed"])
        stage = self.run.root / "validate"
        save(stage / "report.json", dict(passed=False, state="heldout_pending", mode="replay"))
        receipt = load(stage / "receipt.json")
        receipt["files"]["report.json"] = digest(stage / "report.json")
        save(stage / "receipt.json", receipt)
        pin = mt.inspect_legacy_run(self.run.root)["inventory_sha256"]
        with self.assertRaises(mt.IntegrityError):
            mt.migrate_legacy_run(self.run.root, self.destination, trusted_inventory_sha256=pin)
        self.assertFalse(self.destination.exists())


class LegacyCampaignTests(unittest.TestCase):
    def campaign(self, *, fixed=False, opened=True):
        from test_adaptive_campaign import AdaptiveCampaignTests
        fixture = AdaptiveCampaignTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        if fixed:
            fixture.config.write_text(fixture.config.read_text().replace("rounds = 2", "rounds = 2\nadaptive = false"))
            fixture.outcomes = [.25, .16]
        root = fixture.root
        run = mt.Run.initialize(fixture.config, root / "old")
        step = run.advance(execute=True)
        for index in (1, 2):
            packet = run.advance(execute=True, reviewed_plan=step["proposal"])
            results = root / f"results-{index}"
            for key in packet["missing_labels"]:
                job = results / key
                job.mkdir(parents=True)
                for name in ("output.log", "exit-code", "input-hashes"):
                    (job / name).write_text("unit test double\n")
            step = run.advance(execute=True, results=results)
        if fixed:
            self.assertEqual(run.validate(root / "not-mounted", execute=True),
                             {"mode": "real", "passed": False, "state": "heldout_pending"})
        elif opened:
            self.assertTrue(run.validate(root, execute=True)["passed"])
        return root, run

    @staticmethod
    def edit(directory, name, change):
        record = load(directory / name)
        change(record)
        save(directory / name, record)
        receipt = load(directory / "receipt.json")
        receipt["files"][name] = digest(directory / name)
        save(directory / "receipt.json", receipt)

    def test_adaptive_campaign_rejects_rewritten_model_head(self):
        root, run = self.campaign(opened=False)
        self.edit(run.root / "rounds/002/inputs", "config.json", lambda c: c["model"].update(head="other"))
        with self.assertRaises(mt.IntegrityError):
            mt.archive_run(run, root / "bundle")

    def test_adaptive_campaign_rejects_rewritten_inherited_label(self):
        root, run = self.campaign(opened=False)
        inputs = run.root / "rounds/002/inputs"
        row = load(inputs / "inventory.json")["replay"][0]
        self.edit(inputs, "data/" + row["label"], lambda d: d.update(energy=d["energy"] + 1.0))
        with self.assertRaises(mt.IntegrityError):
            mt.archive_run(run, root / "bundle")

    def test_equivalent_relative_data_paths_are_checked_against_the_same_receipts(self):
        root, run = self.campaign(fixed=True)
        for item in (run.root, run.root / "rounds/002"):
            self.edit(item / "inputs", "inventory.json", lambda d: d["development"][0].update(
                geometry="./dev.extxyz", label="./dev.json"))
        self.edit(run.root / "rounds/002/inputs", "inventory.json", lambda d: d["replay"][0].update(
            geometry=d["replay"][0]["geometry"].replace("/", "//"), label="./" + d["replay"][0]["label"]))
        meta = mt.archive_run(run.root, root / "bundle")
        self.assertFalse(meta["test_opened"])

    def test_copied_first_round_and_linked_second_round_remain_terminal(self):
        root, run = self.campaign()
        # Ordinary directory copies split v0.7 hardlinks. A later fit can add another one.
        first = run.root / "train/candidate.pth.tar"
        train = run.root / "rounds/002/train"
        winner = train / load(train / "report.json")["candidates"][0]["candidate"]
        active = train / "candidate.pth.tar"
        active.unlink()
        active.hardlink_to(winner)
        self.assertEqual((first.stat().st_nlink, active.stat().st_nlink), (1, 2))
        info = mt.inspect_legacy_run(run.root)
        self.assertEqual([entry["active"] for entry in info["candidate_links"]],
                         ["rounds/002/train/candidate.pth.tar"])
        with patch.object(mt.Run, "_evaluation", side_effect=AssertionError("unexpected evaluation")):
            migrated = mt.migrate_legacy_run(run.root, root / "new", trusted_inventory_sha256=info["inventory_sha256"])
            archive = root / "bundle"
            report = mt.archive_run(migrated, archive)
            self.assertEqual((report["round"], report["labels_spent"], report["test_opened"]), (2, 2, True))
            restored = mt.restore_run(archive, root / "restored",
                                      trusted_manifest_sha256=digest(archive / "run_manifest.json"))
            self.assertTrue(load(restored.root / ".handoff.json")["test_opened"])
            with self.assertRaisesRegex(ValueError, "terminal"):
                restored.execute_stage("validate_export", execute=True)
            with self.assertRaises(ValueError):
                mt.inspect_legacy_run(restored.root)
        first.write_bytes(b"not the selected checkpoint")
        with self.assertRaises(ValueError):
            mt.inspect_legacy_run(run.root)

    def test_fixed_final_rejection_preserves_all_rounds_and_cannot_resume(self):
        root, run = self.campaign(fixed=True)
        last = run.root / "rounds/002"
        for train in (run.root / "train", last / "train"):
            active = train / "candidate.pth.tar"
            active.unlink()
            active.hardlink_to(train / load(train / "report.json")["candidates"][0]["candidate"])
        inventory = mt.inspect_legacy_run(run.root)
        self.assertEqual(len(inventory["candidate_links"]), 2)
        with patch.object(mt.Run, "_evaluation", side_effect=AssertionError("unexpected evaluation")):
            with self.assertRaises(ValueError):
                mt.migrate_legacy_run(last, root / "detached",
                                      trusted_inventory_sha256=mt.inspect_legacy_run(last)["inventory_sha256"])
            migrated = mt.migrate_legacy_run(run.root, root / "new", trusted_inventory_sha256=inventory["inventory_sha256"])
            bundle = root / "bundle"
            # For forensic migration all historical epoch files must remain present.
            meta = mt.archive_run(migrated, bundle, checkpoint_policy="all")
            self.assertEqual((meta["round"], meta["stage"], meta["stop_reason"], meta["labels_spent"]),
                             (2, "finetune", "development_gate_failed", 2))
            self.assertIs(meta["test_opened"], False)
            self.assertIs(meta["can_continue"], False)
            pin = digest(bundle / "run_manifest.json")
            restored = mt.restore_run(bundle, root / "restored", trusted_manifest_sha256=pin)
            for name, expected in inventory["files"].items():
                self.assertEqual(digest(restored.root / name), expected)
            self.assertEqual(mt.inspect_legacy_run(run.root), inventory)
            self.assertEqual(restored.summary()["next"], "no_admitted_candidate")
            self.assertEqual(restored.validate()["state"], "heldout_pending")
            for stage in ("sample_select", "finetune", "validate_export"):
                with self.assertRaises(mt.StageOrderError):
                    restored.execute_stage(stage, execute=True)
            with mt.TrustPolicy(manifest_sha256=pin).activate(), self.assertRaises(mt.IntegrityError):
                mt.restore_run(bundle, root / "service")
            compact = root / "compact"
            light = mt.archive_run(migrated, compact)
            self.assertTrue(light["omitted_checkpoints"])
            copy = mt.restore_run(compact, root / "copy",
                                  trusted_manifest_sha256=digest(compact / "run_manifest.json"))
            self.assertEqual(copy.summary()["next"], "no_admitted_candidate")
            self.assertEqual(copy.validate()["state"], "heldout_pending")
            with self.assertRaises(mt.StageOrderError):
                copy.execute_stage("validate_export", execute=True)

    def test_fixed_pending_rejects_incomplete_or_conflicting_campaigns(self):
        root, run = self.campaign(fixed=True)

        edit = self.edit
        for case in ("early", "adaptive", "implicit", "nonbool", "parent", "gates", "evaluation", "model", "replay",
                     "prior_admission", "prior_validation", "prior_continuation", "start"):
            with self.subTest(case=case):
                source = root / case
                shutil.copytree(run.root, source)
                last = source / "rounds/002"
                if case == "early":
                    for stage in (source, last):
                        edit(stage / "inputs", "config.json", lambda c: c["sampling"].update(rounds=3))
                elif case in ("adaptive", "nonbool", "implicit"):
                    edit(last / "inputs", "config.json", lambda c: c["sampling"].pop("adaptive") if case == "implicit"
                         else c["sampling"].update(adaptive=True if case == "adaptive" else 0))
                elif case == "parent":
                    edit(last / "inputs", "config.json", lambda c: c["iteration_parent"].update(train_receipt_sha256="f"*64))
                elif case == "gates":
                    edit(last / "inputs", "config.json", lambda c: c["gates"].update(force_eV_A=1.0))
                elif case == "evaluation":
                    edit(last / "inputs", "inventory.json", lambda d: d["evaluation"][0].update(label_sha256="a"*64))
                elif case == "model":
                    edit(last / "inputs", "config.json", lambda c: c["model"].update(head="other"))
                elif case == "replay":
                    carried = load(last / "inputs/inventory.json")["replay"][0]
                    edit(last / "inputs", "data/" + carried["label"], lambda d: d.update(energy=d["energy"] + 1.0))
                elif case in ("prior_admission", "start"):
                    change = {"admitted": 1} if case == "prior_admission" else {"starting_checkpoint_sha256": "0"*64}
                    edit(source / "train", "report.json", lambda f: f.update(change))
                    train_hash = digest(source / "train/receipt.json")
                    edit(last / "inputs", "config.json", lambda c: c["iteration_parent"].update(train_receipt_sha256=train_hash))
                else:
                    stage = source / ("validate" if case == "prior_validation" else "continuation")
                    stage.mkdir()
                    data = ({"passed": True, "checkpoint_sha256": load(source / "train/report.json")["sha256"],
                             "label_hashes": {r["id"]: r["label_sha256"] for r in run.inventory["evaluation"]}}
                            if case == "prior_validation" else
                            {"action": "stop", "stop_reason": "unexpected", "labels_spent": 1, "labels_remaining": 1})
                    save(stage / "report.json", data)
                    save(stage / "receipt.json", dict(schema_version=1, files={"report.json": digest(stage / "report.json")}))
                with self.assertRaises(ValueError):
                    mt.archive_run(source, root / f"{case}-bundle")
                self.assertFalse((root / f"{case}-bundle").exists())


class LegacyPendingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        config = mt.make_example(self.root / "project", recipe="periodic")
        label = config.parent / load(config.parent / "inventory.json")["development"][0]["label"]
        record = load(label)
        record["forces"][0][0] += 1.
        save(label, record)
        self.run = mt.Run.initialize(config, self.root / "old")
        proposal = self.run.advance()["proposal"]
        self.assertEqual(self.run.advance(reviewed_plan=proposal)["next"], "no_admitted_candidate")
        active = self.run.root / "train/candidate.json"
        active.unlink()
        active.hardlink_to(self.run.root / "train/candidates/synthetic-001.json")
        self.pending = self.run.validate()
        self.assertEqual(self.pending, {"passed": False, "state": "heldout_pending", "mode": "replay"})
        self.stage = self.run.root / "validate"

    def migrate(self):
        pin = mt.inspect_legacy_run(self.run.root)["inventory_sha256"]
        return mt.migrate_legacy_run(self.run.root, self.root / "new", trusted_inventory_sha256=pin)

    def test_rejected_candidate_is_archived_without_opening_or_resuming(self):
        with patch.object(mt.Run, "_evaluation", side_effect=AssertionError("unexpected evaluation")):
            migrated = self.migrate()
            bundle = self.root / "bundle"
            report = mt.archive_run(migrated, bundle)
            self.assertEqual((report["stage"], report["stop_reason"]), ("finetune", "development_gate_failed"))
            self.assertIs(report["test_opened"], False)
            self.assertIs(report["can_continue"], False)
            pin = digest(bundle / "run_manifest.json")
            restored = mt.restore_run(bundle, self.root / "restored", trusted_manifest_sha256=pin)
            self.assertEqual(digest(restored.root / "validate/report.json"), digest(self.stage / "report.json"))
            self.assertEqual(restored.validate(), self.pending)
            self.assertFalse(restored.advance()["validation_passed"])
            for stage in ("sample_select", "finetune", "validate_export"):
                with self.assertRaises(mt.StageOrderError):
                    restored.execute_stage(stage, execute=True)
            with mt.TrustPolicy(manifest_sha256=pin).activate(), self.assertRaises(mt.IntegrityError):
                mt.restore_run(bundle, self.root / "service")

    def test_inexact_pending_status_and_missing_or_wrong_dependency_are_rejected(self):
        report = self.stage / "report.json"
        receipt = self.stage / "receipt.json"
        original = load(receipt)
        for change in ({"passed": 0}, {"passed": True}, {"mode": "real"}, {"label_hashes": {}},
                       {"state": "unknown"}, None):
            with self.subTest(change=change):
                save(report, self.pending | change if change is not None else {})
                save(receipt, dict(original, files={"report.json": digest(report)}))
                with self.assertRaises(ValueError):
                    self.migrate()
                self.assertFalse((self.root / "new").exists())
        save(report, self.pending)
        for dependency in ({}, {"train": "a" * 64}):
            save(receipt, dict(original, dependencies=dependency))
            with self.assertRaises(ValueError):
                self.migrate()
            self.assertFalse((self.root / "new").exists())

    def test_regression_must_match_frozen_diagnosis_when_absolute_gates_pass(self):
        config = mt.make_example(self.root / "regression", recipe="periodic")
        inventory = load(config.parent / "inventory.json")
        row = inventory["development"][0]
        row["regression"] = True
        save(config.parent / "inventory.json", inventory)
        label = load(config.parent / row["label"])
        label["forces"][1][0] *= .65
        save(config.parent / row["label"], label)
        self.run = mt.Run.initialize(config, self.root / "regressed")
        self.run.advance(reviewed_plan=self.run.advance()["proposal"])
        train = self.run.root / "train"
        active = train / "candidate.json"
        active.unlink()
        active.hardlink_to(train / "candidates/synthetic-001.json")
        fit = load(train / "report.json")
        self.assertTrue(fit["development"]["passed"])
        self.assertTrue(fit["regressions"])
        self.assertEqual(self.run.validate(), self.pending)
        result = mt.archive_run(self.migrate(), self.root / "bundle")
        self.assertIs(result["test_opened"], False)
        self.assertIs(result["can_continue"], False)
        # Even a rewritten chain of file receipts cannot manufacture the numerical increase.
        for row in (fit, fit["candidates"][0]):
            row["regressions"][0]["increase"] += 1.
        save(train / "report.json", fit)
        receipt = load(train / "receipt.json")
        receipt["files"]["report.json"] = digest(train / "report.json")
        save(train / "receipt.json", receipt)
        pending = self.run.root / "validate/receipt.json"
        save(pending, dict(load(pending), dependencies={"train": digest(train / "receipt.json")}))
        pin = mt.inspect_legacy_run(self.run.root)["inventory_sha256"]
        with self.assertRaises(mt.IntegrityError):
            mt.migrate_legacy_run(self.run.root, self.root / "forged", trusted_inventory_sha256=pin)
