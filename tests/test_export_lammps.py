"""Only compute-side trust authorizes MACE deserialization."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mlip_tune as api
from matris_workflow.backends import mace
from matris_workflow.manifest import digest


class ExportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "input.model"
        self.model.write_bytes(b"untrusted")
        self.settings = dict(interface="libtorch", accelerator="cpu", dtype="float64")
        self.out = self.root / "export"

    def test_only_unambiguous_heads(self):
        self.assertEqual(mace.select_head(SimpleNamespace(heads=["default"]), None), "default")
        with self.assertRaisesRegex(ValueError, "heads"):
            mace.select_head(SimpleNamespace(), None)
        multiple = SimpleNamespace(heads=["default", "target"])
        self.assertEqual(mace.select_head(multiple, "target"), "target")
        for heads, head in ((multiple.heads, None), (["default"], "Default"),
                            (["a", "a"], "a"), ([], None)):
            with self.subTest(heads=heads), self.assertRaisesRegex(ValueError, "head"):
                mace.select_head(SimpleNamespace(heads=heads), head)

    def test_wrong_digest_or_links_never_reach_pickle(self):
        sha = digest(self.model)
        with patch.object(mace, "load_native") as load:
            for bad in (None, "0"*64, sha.upper(), "bad"):
                with self.subTest(digest=bad), self.assertRaises(ValueError):
                    api.export_lammps(self.model, self.out, trusted_model_sha256=bad, **self.settings)
            for link in ("symlink", "hardlink"):
                path = self.root / link
                getattr(path, link + "_to")(self.model)
                with self.subTest(link=link), self.assertRaises(ValueError):
                    api.export_lammps(path, self.out, trusted_model_sha256=sha, **self.settings)
            self.assertFalse(self.out.exists())
            load.assert_not_called()

    def test_site_root_cannot_follow_aliases_or_escape(self):
        site = self.root / "site"
        site.mkdir()
        (site / "alias").symlink_to(self.root)
        clean = site / "verified.model"
        clean.write_bytes(self.model.read_bytes())
        for target in (self.model, site / "alias" / self.model.name,
                       site / ".." / self.model.name, clean):
            with self.subTest(target=target), self.assertRaises(ValueError):
                api.export_lammps(target, self.out, trusted_model_root=site, **self.settings)
        clean.chmod(0o400)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            api.export_lammps(clean, self.out, trusted_model_sha256="1" * 64,
                              trusted_model_root=site, **self.settings)

    def test_interface_accelerator_precision_and_overwrite_fail_closed(self):
        for invalid in (dict(interface="kokkos"), dict(accelerator="gpu"), dict(dtype="auto"),
                        dict(interface="mliap", accelerator="cpu")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                api.export_lammps(self.model, self.out, trusted_model_sha256=digest(self.model),
                                  **(self.settings | invalid))
        self.out.mkdir()
        (self.out / "owned").write_bytes(b"keep")
        with self.assertRaises(ValueError):
            api.export_lammps(self.model, self.out, trusted_model_sha256=digest(self.model), **self.settings)
        self.assertEqual((self.out / "owned").read_bytes(), b"keep")

    def test_site_digest_is_mandatory_in_service_mode_even_for_local_calculator(self):
        with patch.dict(os.environ, {"MLIPTUNE_TRUSTED_MODEL_SHA256": "0"*64}):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                mace.calculator(self.model, {"device": "cpu", "sha256": digest(self.model)})

    @unittest.skipUnless(os.environ.get("MLIPTUNE_MACE_WEIGHT"), "real MACE model required")
    def test_failed_conversion_restores_callers_dtype(self):
        import torch
        caller = torch.get_default_dtype()
        requested = "float64" if caller != torch.float64 else "float32"
        observed = []

        def fail(*args, **kwargs):
            observed.append(torch.get_default_dtype())
            torch.set_default_dtype(getattr(torch, requested))
            raise RuntimeError("conversion failed")

        try:
            with patch.object(mace, "load_native", side_effect=fail), self.assertRaisesRegex(RuntimeError, "failed"):
                api.export_lammps(self.model, self.out, trusted_model_sha256=digest(self.model),
                                  **(self.settings | {"dtype": requested}))
            self.assertEqual(observed, [getattr(torch, requested)])
            self.assertEqual(torch.get_default_dtype(), caller)
            self.assertFalse(self.out.exists())
        finally:
            torch.set_default_dtype(caller)

    @unittest.skipUnless(os.environ.get("MLIPTUNE_MACE_WEIGHT") and importlib.util.find_spec("cuequivariance_torch"),
                         "real MACE and ML-IAP conversion dependencies required")
    def test_mliap_all_floating_parameters_and_buffers_follow_export_dtype(self):
        import torch
        path = Path(os.environ["MLIPTUNE_MACE_WEIGHT"])
        caller = torch.get_default_dtype()
        try:
            for precision in ("float32", "float64"):
                with self.subTest(precision=precision):
                    expected = getattr(torch, precision)
                    other = torch.float64 if precision == "float32" else torch.float32
                    torch.set_default_dtype(other)
                    output = self.root / precision
                    result = api.export_lammps(path, output, trusted_model_sha256=digest(path),
                                               interface="mliap", accelerator="kokkos", dtype=precision)
                    self.assertEqual(torch.get_default_dtype(), other)
                    self.assertEqual(result["dtype"], precision)
                    self.assertFalse(result["md_validated"])
                    self.assertFalse(result["irradiation_validated"])
                    artifact = output / result["artifact"]
                    self.assertEqual(digest(artifact), result["artifact_sha256"])
                    unified = torch.load(artifact, map_location="cpu", weights_only=False)
                    self.assertEqual(unified.dtype, expected)
                    self.assertEqual(unified.element_types, result["elements"])
                    self.assertAlmostEqual(unified.rcutfac * 2, result["cutoff_A"])
                    for collection in (unified.model.parameters(), unified.model.buffers()):
                        self.assertEqual({p.dtype for p in collection if p.is_floating_point()}, {expected})
        finally:
            torch.set_default_dtype(caller)

    @unittest.skipUnless(os.environ.get("MLIPTUNE_MACE_WEIGHT"), "real MACE model required")
    def test_real_libtorch_export(self):
        import torch
        path = Path(os.environ["MLIPTUNE_MACE_WEIGHT"])
        reference = sha256(path.read_bytes()).hexdigest()
        result = api.export_lammps(path, self.out, trusted_model_sha256=reference, **self.settings)
        self.assertEqual(result, json.loads((self.out / "export_manifest.json").read_text()))
        self.assertEqual({key: result[key] for key in self.settings}, self.settings)
        self.assertEqual(result["model_sha256"], reference)
        self.assertEqual(result["kind"], "mace_potential")
        self.assertEqual(result["schema_version"], 1)
        self.assertIs(result["md_validated"], False)
        self.assertIs(result["irradiation_validated"], False)
        self.assertEqual(result["evidence"], {})
        artifact = self.out / result["artifact"]
        self.assertEqual(result["artifact_sha256"], digest(artifact))
        wrapped = torch.jit.load(str(artifact), map_location="cpu")
        from ase.data import chemical_symbols
        self.assertEqual(result["elements"], [chemical_symbols[z] for z in wrapped.atomic_numbers.tolist()])
        self.assertEqual(result["cutoff_A"], float(wrapped.r_max))
        self.assertEqual(result["head"], wrapped.model.heads[wrapped.head.item()])
        self.assertEqual(wrapped.r_max.dtype, torch.float64)
        self.assertEqual({p.dtype for p in wrapped.buffers() if p.is_floating_point()}, {torch.float64})


class DerivedWeightTests(unittest.TestCase):
    def test_site_to_project_to_run_requires_a_verified_path_for_each_copy(self):
        from matris_workflow.trust import copy_checkpoint, model_source
        with TemporaryDirectory() as temp:
            root = Path(temp)
            site = root / "site"
            site.mkdir()
            original = site / "base.model"
            original.write_bytes(b"approved")
            original.chmod(0o400)
            upload = root / "upload.model"
            upload.write_bytes(original.read_bytes())
            with patch.dict(os.environ, {"MLIPTUNE_TRUSTED_MODEL_ROOT": str(site),
                                         "MLIPTUNE_TRUSTED_MODEL_SHA256": digest(original)}):
                with self.assertRaisesRegex(ValueError, "outside"):
                    copy_checkpoint(upload, root / "forged.model")
                project = root / "project.model"
                copy_checkpoint(original, project)
                frozen = root / "starting.model"
                copy_checkpoint(project, frozen)
                self.assertEqual(model_source(frozen)[1], digest(original))
                frozen.write_bytes(b"replaced")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    model_source(frozen)
