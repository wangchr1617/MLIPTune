"""Explicit model policies and the compatibility bridge for existing workers."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mlip_tune as mt
from matris_workflow import samplers, trust
from matris_workflow.manifest import digest


def _spawn_probe(packet, other):
    from matris_workflow.backends import mace
    from test_legacy_mace import old_model

    def inspect(job):
        pin = trust.model_source(job[1])[1]
        try:
            trust.model_source(other)
            leaked = True
        except mt.IntegrityError:
            leaked = False
        try:
            mace.select_head(old_model(), "Default", legacy_ef=True)
            compatible = True
        except ValueError:
            compatible = False
        return trust.service_mode(), pin, leaked, compatible

    previous = trust.current_policy()
    with patch.object(samplers, "md_job", side_effect=inspect):
        result = samplers._worker_md_job(packet)
    return result, previous == trust.current_policy(), trust._grant(packet[0][1])


class ModelTrustTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "start.model"
        self.base.write_bytes(b"native checkpoint placeholder")
        self.sha = digest(self.base)

    def test_standalone_does_not_require_a_platform_or_relax_strict_loading(self):
        self.assertFalse(trust.service_mode())
        self.assertEqual(trust.model_source(self.base), (self.base, None))
        with self.assertRaises(mt.IntegrityError):
            trust.model_source(self.base, strict=True)
        with mt.TrustPolicy().activate():
            self.assertTrue(trust.service_mode())
            with self.assertRaises(mt.IntegrityError):
                trust.model_source(self.base, trusted_model_sha256=self.sha)
            with self.assertRaises(mt.IntegrityError):
                trust.worker_pin(self.base)
        self.assertFalse(trust.service_mode())

    def test_public_import_does_not_load_native_backends_or_edit_trust_settings(self):
        script = """import os, sys
before = dict(os.environ)
import mlip_tune
assert not {'torch', 'mace', 'matris', 'sevenn', 'e3nn'} & set(sys.modules)
keys = {k for k in before.keys() | os.environ.keys() if k.startswith(('MLIPTUNE_', 'TORCH_'))}
assert all(before.get(k) == os.environ.get(k) for k in keys)
"""
        subprocess.run([sys.executable, "-B", "-c", script], check=True)

    def test_explicit_scope_isolates_worker_grants(self):
        copy = self.root / "copy.model"
        policy = mt.TrustPolicy(model_sha256=self.sha)
        with policy.activate():
            self.assertEqual(trust.worker_pin(self.base), self.sha)
            trust.copy_checkpoint(self.base, copy)
            self.assertEqual(trust.model_source(copy)[0].read(), self.base.read_bytes())
            copy.write_bytes(b"different candidate")
            with self.assertRaises(mt.IntegrityError):
                trust.model_source(copy)
            with self.assertRaises(mt.IntegrityError), mt.TrustPolicy().activate():
                self.fail("nested policy replaced an active policy")
        trust_map = {str(copy): digest(copy)}
        policy = mt.TrustPolicy(artifacts=trust_map)
        trust_map.clear()
        with policy.activate():
            self.assertEqual(trust.model_source(copy)[1], digest(copy))
        with mt.TrustPolicy().activate():
            with self.assertRaises(mt.IntegrityError):
                trust.model_source(copy)

    def test_legacy_environment_must_not_be_overridden(self):
        with patch.dict(os.environ, {"MLIPTUNE_TRUSTED_MODEL_SHA256": "0" * 64}):
            with self.assertRaises(mt.IntegrityError):
                trust.model_source(self.base, trusted_model_sha256=self.sha)
            with self.assertRaises(mt.IntegrityError), mt.TrustPolicy(model_sha256=self.sha).activate():
                self.fail("overrode the trusted environment")
        with patch.dict(os.environ, {"MLIPTUNE_TRUSTED_RUN_MANIFEST_SHA256": self.sha}):
            with self.assertRaises(mt.IntegrityError):
                trust.model_source(self.base, trusted_model_root=self.root)
        for invalid in ("", "{}", "{", '["bad"]'):
            with self.subTest(value=invalid), patch.dict(os.environ, {"MLIPTUNE_TRUSTED_ARTIFACTS": invalid}):
                with self.assertRaises(ValueError):
                    trust.model_source(self.base)

    def test_changed_worker_environment_cannot_reuse_prior_grants(self):
        derived = self.root / "trained.model"
        with patch.dict(os.environ, {"MLIPTUNE_TRUSTED_MODEL_SHA256": self.sha}):
            trust.copy_checkpoint(self.base, derived)
            self.assertEqual(trust.model_source(derived)[1], self.sha)
        with patch.dict(os.environ, {"MLIPTUNE_TRUSTED_MODEL_SHA256": "0" * 64}):
            with self.assertRaises(mt.IntegrityError):
                trust.model_source(derived)
        self.assertEqual(trust.model_source(derived), (derived, None))

    def test_mace_import_environment_is_restored_even_on_failure(self):
        key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
        for before in (None, "0"):
            with patch.dict(os.environ):
                os.environ.pop(key, None)
                if before is not None:
                    os.environ[key] = before
                with self.assertRaises(RuntimeError), trust.mace_runtime():
                    os.environ[key] = "1"
                    raise RuntimeError("backend import failed")
                self.assertEqual(os.environ.get(key), before)

    def test_spawn_worker_uses_only_the_job_model_and_preserves_managed_mode(self):
        # Another file with identical bytes is outside the job, even when a parent pin would allow it.
        other = self.root / "other.model"
        other.write_bytes(self.base.read_bytes())
        job = ("mace", self.base)
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
            with mt.TrustPolicy(model_sha256=self.sha).activate():
                packet = (job, trust.worker_pin(self.base), trust.service_mode())
                result = pool.submit(_spawn_probe, packet, other).result(timeout=30)
                self.assertEqual(result, ((True, self.sha, False, False), True, None))
            result = pool.submit(_spawn_probe, (job, None, False), other).result(timeout=30)
            self.assertEqual(result, ((False, None, True, True), True, None))
            with self.assertRaises(mt.IntegrityError):
                pool.submit(_spawn_probe, (job, None, True), other).result(timeout=30)
            self.base.write_bytes(b"changed after dispatch")
            with self.assertRaises(mt.IntegrityError):
                pool.submit(_spawn_probe, packet, other).result(timeout=30)
        self.base.write_bytes(other.read_bytes())
        with patch.dict(os.environ, {"MLIPTUNE_TRUSTED_MODEL_SHA256": self.sha}):
            with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
                result = pool.submit(_spawn_probe, packet, other).result(timeout=30)
                self.assertEqual(result, ((True, self.sha, False, False), True, None))

    def test_manifest_pin_is_independent_of_model_authorization(self):
        run = mt.Run.initialize(mt.make_example(self.root / "demo", recipe="periodic"), self.root / "run")
        run.execute_stage("prepare")
        bundle = self.root / "bundle"
        mt.archive_run(run, bundle, run_id="legacy")
        pin = digest(bundle / "run_manifest.json")
        with mt.TrustPolicy(manifest_sha256=pin).activate():
            with self.assertRaises(mt.IntegrityError):
                mt.restore_run(bundle, self.root / "bad", trusted_manifest_sha256="1" * 64)
            restored = mt.restore_run(bundle, self.root / "restored", expected_stage="prepare")
            self.assertEqual(restored.inventory, run.inventory)
