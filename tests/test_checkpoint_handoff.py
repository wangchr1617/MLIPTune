"""A light handoff must preserve evidence and round transitions without every epoch weight."""
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mlip_tune as mt
from matris_workflow.manifest import digest, load, save
from matris_workflow.trust import model_source
import test_adaptive_campaign
from test_v070_cli import invoke


class CheckpointHandoffTests(unittest.TestCase):
    def setUp(self):
        case = test_adaptive_campaign.AdaptiveCampaignTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        self.case = case
        self.root = case.root.resolve()
        weights = self.root / "start.pth.tar"
        self.enterContext(mt.TrustPolicy(model_sha256=digest(weights)).activate())

    def start(self, *, committee=True, early=False):
        self.case.outcomes = ([.25] if early else [.16, .15, .25, .24] if committee else [.16, .25])
        with self.case.config.open("a") as config:
            config.write("\n[training]\nepochs=3\n")
            if committee:
                config.write("ensemble_seeds=[3,5]\nensemble_bootstrap=true\n[selection]\ntop_fraction=0.1\n")
        run = mt.Run.initialize(self.case.config, self.root / "campaign")
        run.execute_stage("prepare", execute=True)
        self.fit_round(run, 1)
        return run

    def fit_round(self, run, index):
        if index > 1:
            run.execute_stage("sample_select", execute=True)
        active = Path(run.summary()["active_run"])
        step = run.execute_stage("sample_select", execute=True, reviewed_plan=active / "propose/report.json")
        for job in step["jobs"]:
            case = self.root / f"results-{index}" / job["id"]
            case.mkdir(parents=True)
            for name in ("output.log", "exit-code", "input-hashes"):
                (case / name).write_text("synthetic output")
        if index > 1:
            mt.archive_run(run, self.root / "picked")
            run = self.restore(self.root / "picked", "round-two-label")
        run.execute_stage("dft_label", results=self.root / f"results-{index}")
        if index > 1:
            mt.archive_run(run, self.root / "labeled")
            run = self.restore(self.root / "labeled", "round-two-fit")
        run.execute_stage("finetune", execute=True)
        return run

    def restore(self, bundle, name="restored", **kw):
        return mt.restore_run(bundle, self.root / name,
                              trusted_manifest_sha256=digest(bundle / "run_manifest.json"), **kw)

    def test_selected_only_keeps_receipts_and_committee_through_two_rounds_and_validation(self):
        run = self.start()
        original = run._report("train")
        directory = self.root / "selected"
        meta = mt.archive_run(run, directory, run_id="test")
        self.assertEqual(meta["checkpoint_policy"], "selected_only")
        self.assertEqual(len(meta["omitted_checkpoints"]), 4)
        members = original["ensemble"]["members"]
        self.assertEqual(len(members), 2)
        restored = self.restore(directory)
        train = restored.root / "train"
        self.assertEqual(restored._report("train"), original)
        self.assertEqual(digest(train / "receipt.json"), digest(run.root / "train/receipt.json"))
        self.assertEqual(digest(train / "candidate.pth.tar"), original["sha256"])
        for item in original["candidates"]:
            path = train / item["candidate"]
            key = "run/train/" + item["candidate"]
            if item["candidate"] in {m["candidate"] for m in members}:
                self.assertEqual(model_source(path)[1], item["sha256"])
                self.assertNotIn(key, meta["omitted_checkpoints"])
            else:
                self.assertFalse(path.exists())
                self.assertEqual(meta["omitted_checkpoints"][key], item["sha256"])
                self.assertTrue((run.root / "train" / item["candidate"]).is_file())
        restored = self.fit_round(restored, 2)
        final = self.root / "final"
        fit = mt.archive_run(restored, final)
        self.assertEqual((fit["round"], fit["labels_spent"], len(fit["omitted_checkpoints"])), (2, 2, 8))
        parent = meta
        for label in ("picked", "labeled", "final"):
            current = load(self.root / label / "run_manifest.json")
            self.assertEqual(current["parent_archive_sha256"], parent["archive_sha256"])
            parent = current
        last = self.restore(final, "last")
        self.assertTrue(last.execute_stage("validate_export", evaluation_root=self.root, execute=True)["passed"])
        checked = mt.archive_run(last, self.root / "scored")
        self.assertTrue(checked["test_opened"])
        frozen = self.restore(self.root / "scored", "frozen")
        self.assertEqual(frozen.summary()["round"], 2)
        with self.assertRaises(mt.StageOrderError):
            frozen.execute_stage("validate_export", evaluation_root=self.root, execute=True)

    def test_all_and_legacy_full_keep_every_byte(self):
        run = self.start(committee=False)
        target = self.root / "all"
        meta = mt.archive_run(run, target, checkpoint_policy="all")
        self.assertEqual(meta["checkpoint_policy"], "all")
        self.assertEqual(meta["omitted_checkpoints"], {})
        manifest = target / "run_manifest.json"
        for name in ("all-copy", "legacy-copy"):
            if name == "legacy-copy":
                save(manifest, {k: v for k, v in meta.items() if k not in ("checkpoint_policy", "omitted_checkpoints")})
            restored = self.restore(target, name)
            self.assertEqual(len(list((restored.root / "train/candidates").glob("*.pth.tar"))), 3)
            for item in meta["files"]:
                self.assertEqual(digest(restored.root / item["path"].removeprefix("run/")), item["sha256"])

    def test_single_model_cannot_upgrade_missing_epochs_or_forge_policy(self):
        run = self.start(committee=False, early=True)
        target = self.root / "light"
        meta = mt.archive_run(run, target)
        self.assertEqual(len(meta["omitted_checkpoints"]), 3)
        restored = self.restore(target)
        self.assertEqual(digest(restored.checkpoint_path()), run._report("train")["sha256"])
        restored.execute_stage("validate_export", execute=True, evaluation_root=self.root)
        with self.assertRaises(mt.IntegrityError):
            mt.archive_run(restored, self.root / "impossible", checkpoint_policy="all")
        omitted = meta["omitted_checkpoints"]
        missing = next(iter(omitted))
        for label, fields in (
            ("unknown", {"checkpoint_policy": "latest"}),
            ("rebrand", {"checkpoint_policy": "all"}),
            ("partial", {"omitted_checkpoints": {missing: omitted[missing]}}),
            ("wrong", {"omitted_checkpoints": {**omitted, missing: "b"*64}}),
            ("active", {"omitted_checkpoints": {**omitted, "run/train/candidate.pth.tar": "b"*64}}),
            ("traversal", {"omitted_checkpoints": {**omitted, "run/../other": "b"*64}}),
            ("full", {"checkpoint_policy": "all", "omitted_checkpoints": {}}),
            ("legacy", {}),
            ("one-field", {}),
        ):
            data = dict(meta, **fields)
            if label == "legacy":
                del data["checkpoint_policy"], data["omitted_checkpoints"]
            if label == "one-field":
                del data["omitted_checkpoints"]
            save(target / "run_manifest.json", data)
            with self.subTest(case=label), self.assertRaises(mt.IntegrityError):
                self.restore(target, label)
            self.assertFalse((self.root / label).exists())

    def test_no_model_rehash_after_streaming_and_no_unregistered_reinsertion(self):
        run = self.start(committee=False)
        directory = self.root / "light"
        # Native weights must flow through the checked file descriptor during
        # packing and the extraction stream on restore, never a second read.
        original = io.open

        def audit(file, mode="r", *args, **kw):
            if not isinstance(file, int) and str(file).endswith(".pth.tar") and "r" in mode:
                self.fail(f"Model reopened: {file}")
            return original(file, mode, *args, **kw)

        with patch("io.open", audit):
            meta = mt.archive_run(run, directory)
            restored = self.restore(directory)
        name = next(iter(meta["omitted_checkpoints"])).removeprefix("run/")
        target = restored.root / name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes((run.root / name).read_bytes())
        with self.assertRaises(mt.IntegrityError):
            restored._report("train")

    def test_omitted_sources_still_require_verified_bytes(self):
        run = self.start(committee=False)
        candidate = run.root / "train" / run._report("train")["candidates"][-1]["candidate"]
        candidate.write_bytes(b"bad")
        for mode in ("selected_only", "all"):
            with self.subTest(mode=mode), self.assertRaises(mt.IntegrityError):
                mt.archive_run(run, self.root / mode, checkpoint_policy=mode)
            self.assertFalse((self.root / mode).exists())

    def test_independent_plot_after_first_round_stop_uses_campaign_baseline(self):
        run = self.start(committee=False, early=True)
        self.assertFalse((run.root / "rounds").exists())
        with self.assertRaises(ValueError):
            run.plot_forces("independent", self.root / "before", execute=True, evaluation_root=self.root)
        run.execute_stage("validate_export", execute=True, evaluation_root=self.root)
        run.plot_forces("independent", self.root / "plot", execute=True, evaluation_root=self.root)
        self.assertTrue((self.root / "plot").is_dir())
        data = self.root / "held.json"
        data.write_bytes(data.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "digest"):
            run.plot_forces("independent", self.root / "after", execute=True, evaluation_root=self.root)


class HandoffLimitTests(unittest.TestCase):
    def test_cli_limits_on_restore_and_stage_measure_unpacked_bytes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = mt.Run.initialize(mt.make_example(root / "demo", recipe="periodic"), root / "run")
            run.execute_stage("prepare")
            source = root / "source"
            code, data, err = invoke("archive-run", "--run", str(run.root), "--output", str(source),
                                     "--checkpoint-policy", "all")
            self.assertEqual((code, err), (0, ""))
            limit = sum(item["size"] for item in json.loads(data)["files"])
            with patch.dict(os.environ, {"MLIPTUNE_TRUSTED_RUN_MANIFEST_SHA256": digest(source / "run_manifest.json")}):
                for action in (("restore-run",), ("stage", "sample_select")):
                    target = root / action[0]
                    args = [*action, "--bundle", str(source), "--run", str(target)]
                    if action[0] == "stage":
                        args += ["--checkpoint-policy", "all", "--archive-output", str(root / "again"),
                                 "--reviewed-plan", str(target / "propose/report.json")]
                    for bound in ("0", "-1", str(limit-1)):
                        self.assertEqual(invoke(*args, "--max-bytes", bound)[0], 2)
                        self.assertFalse(target.exists())
                    code, _, err = invoke(*args, "--max-bytes", str(limit))
                    self.assertEqual((code, err), (0, ""))
            self.assertEqual(load(root / "again/run_manifest.json")["checkpoint_policy"], "all")
