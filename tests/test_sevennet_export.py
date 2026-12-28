import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from matris_workflow.manifest import digest
from mlip_tune import IntegrityError, integration


class SevenNetExport(unittest.TestCase):
    def test_export_is_atomic_pinned_and_not_a_runtime_approval(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "base.pth"
            path.write_bytes(b"fixture")
            dest = Path(td) / "new"
            with self.assertRaisesRegex(IntegrityError, "trusted"):
                integration.export_model(path, dest, backend="sevennet", interface="ase")
            with self.assertRaisesRegex(IntegrityError, "SHA"):
                integration.export_model(path, dest, backend="sevennet", interface="ase",
                                         trusted_model_sha256="b"*64)
            self.assertFalse(dest.exists())
            metadata = dict(elements=["Si"], cutoff_A=5., dtype="float32", message_passing_layers=3)
            with patch("matris_workflow.backends.sevennet.inspect_checkpoint", return_value=metadata):
                record = integration.export_model(path, dest, backend="sevennet", interface="ase",
                                                  trusted_model_sha256=digest(path))
            self.assertEqual(json.loads((dest / "export_manifest.json").read_bytes()), record)
            self.assertEqual(record["model_sha256"], digest(path))
            self.assertEqual(record["artifact_sha256"], digest(dest / "sevennet.pth"))
            self.assertFalse(record["md_validated"])
            self.assertFalse(record["irradiation_validated"])
            self.assertEqual(record["capabilities"]["tasks"], ["ef", "efs"])
            self.assertEqual(record["elements"], ["Si"])
            self.assertEqual(record["backend"], "sevennet")
            with self.assertRaisesRegex(ValueError, "new export"):
                integration.export_model(path, dest, backend="sevennet", interface="ase",
                                         trusted_model_sha256=digest(path))

    def test_invalid_target_or_conversion_failure_never_publishes(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "base.pth"
            path.write_bytes(b"test")
            dest = Path(root) / "bundle"
            for interface in ("libtorch", "mace", "auto"):
                with self.assertRaisesRegex(ValueError, "interface"):
                    integration.export_model(path, dest, backend="sevennet", interface=interface,
                                             trusted_model_sha256=digest(path))
            with patch("matris_workflow.backends.sevennet.inspect_checkpoint", side_effect=ValueError("invalid")):
                with self.assertRaisesRegex(ValueError, "invalid"):
                    integration.export_model(path, dest, backend="sevennet", interface="mliap",
                                             trusted_model_sha256=digest(path))
            self.assertEqual(list(Path(root).iterdir()), [path])

    @unittest.skipUnless(find_spec("sevenn"), "requires the sevennet extra")
    def test_real_ase_and_torchscript_export(self):
        from test_sevennet_backend import checkpoint
        from sevenn.calculator import SevenNetCalculator
        from ase.build import bulk
        path = checkpoint()
        with TemporaryDirectory() as root:
            for interface in ("ase", "e3gnn"):
                dest = Path(root) / interface
                manifest = integration.export_model(path, dest, backend="sevennet", interface=interface,
                                                    trusted_model_sha256=digest(path))
                file = dest / manifest["artifact"]
                self.assertEqual(digest(file), manifest["artifact_sha256"])
                self.assertIn("Si", manifest["elements"])
                if interface == "ase":
                    atoms = bulk("Si")
                    atoms.calc = SevenNetCalculator(str(file), device="cpu")
                    self.assertLess(atoms.get_potential_energy(), 0.)

    @unittest.skipUnless(find_spec("sevenn"), "requires the sevennet extra")
    def test_real_parallel_delivery_and_mf_selection(self):
        from test_sevennet_backend import checkpoint

        with TemporaryDirectory() as td:
            source = checkpoint(True)
            for modal in (None,"r2scan","bad"):
                with self.assertRaisesRegex(ValueError, "modal"):
                    integration.export_model(source,Path(td)/"rejected",backend="sevennet",interface="ase",
                                             modal=modal,trusted_model_sha256=digest(source))
            path = Path(td)/"output"
            result = integration.export_model(source,path,backend="sevennet",interface="e3gnn/parallel",
                                              modal="PBE",trusted_model_sha256=digest(source))
            self.assertEqual(len(result["files"]),result["message_passing_layers"])
            self.assertEqual(len(list(path.glob("*.pt"))),len(result["files"]))
            self.assertEqual(integration.verify_parallel_export(path,digest(path/"export_manifest.json")),result)

    def test_parallel_directory_is_pinned_in_order_and_closed(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock

        with TemporaryDirectory() as td:
            path=Path(td)/"source.pth"
            path.write_bytes(b"trusted bytes")
            def fake(source,fname,modal=None):
                self.assertEqual(modal,"PBE")
                for i in range(3):
                    (Path(fname)/f"deployed_parallel_{i}.pt").write_bytes(bytes([i,2]))
            deploy=Mock(side_effect=fake)
            meta=dict(elements=["Si","O"],cutoff_A=5.,dtype="float32",message_passing_layers=3,
                      modal="PBE",available_modals=["R2SCAN","PBE"])
            root=Path(td)/"out"
            with patch.dict(sys.modules,{"sevenn.scripts.deploy":SimpleNamespace(deploy_parallel=deploy)}), \
                    patch("matris_workflow.backends.sevennet.inspect_checkpoint",return_value=meta):
                record=integration.export_model(path,root,backend="sevennet",interface="e3gnn/parallel",
                                               modal="PBE",trusted_model_sha256=digest(path))
            deploy.assert_called_once()
            self.assertTrue(integration.backend_capabilities()["backends"]["sevennet"]["multi_fidelity"])
            self.assertEqual([f["name"] for f in record["files"]],[f"deployed_parallel_{i}.pt" for i in range(3)])
            self.assertFalse(record["md_validated"])
            manifest=root/"export_manifest.json"
            pin=digest(manifest)
            self.assertEqual(integration.verify_parallel_export(root,pin),record)
            part=root/"deployed_parallel_1.pt"
            for modified in (part,manifest):
                original=modified.read_bytes()
                modified.write_bytes(b"x"*len(original))
                with self.assertRaises(ValueError):
                    integration.verify_parallel_export(root,pin)
                modified.unlink()
                with self.assertRaises(ValueError):
                    integration.verify_parallel_export(root,pin)
                modified.symlink_to(path)
                with self.assertRaises(ValueError):
                    integration.verify_parallel_export(root,pin)
                modified.unlink()
                modified.write_bytes(original)
            for change in (dict(files=record["files"][::-1]),dict(elements=["Si","Si"]),dict(cutoff_A=0),
                           dict(message_passing_layers=2),dict(modal="SCAN"),dict(dtype="mixed")):
                manifest.write_text(json.dumps({**record,**change}))
                with self.assertRaises(ValueError):
                    integration.verify_parallel_export(root,digest(manifest))
            manifest.write_text(json.dumps(record))
            (root/"extra.pt").write_bytes(b"alien")
            with self.assertRaises(ValueError):
                integration.verify_parallel_export(root,digest(manifest))
