"""CPU restore of e3nn's nested TorchScript without CUDA hardware or research weights."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from matris_workflow.backends import mace
from matris_workflow.manifest import digest
import mlip_tune


def _cuda_archive(module, stream):
    """Change only the storage device string in a synthetic JIT zip."""
    with ZipFile(BytesIO(module.save_to_buffer())) as src, ZipFile(stream, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name.endswith("/data.pkl"):
                # TorchScript uses a length-prefixed BINUNICODE for the device.
                tag = b"X\x03\0\0\0cpu"
                if tag not in data:
                    raise AssertionError("Missing device tag in synthetic TorchScript")
                data = data.replace(tag, b"X\x06\0\0\0cuda:0")
            dst.writestr(name, data)


@unittest.skipUnless(find_spec("torch") and find_spec("e3nn"), "torch and e3nn required")
class CPUCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        # e3nn 0.4 stores slice objects in its bundled Wigner constants.
        safe_globals = getattr(torch.serialization, "safe_globals", None)
        with safe_globals([slice]) if safe_globals else nullcontext():
            from e3nn import o3

        with torch.random.fork_rng(devices=[]):
            model = torch.nn.Module()
            model.register_buffer("atomic_numbers", torch.tensor([14]))
            model.register_buffer("r_max", torch.tensor(6., dtype=torch.float64))
            model.heads = ["default"]
            model.interactions = model.products = []
            model.__codegen__ = ["unrelated metadata"]
            model.readouts = o3.Linear("0e", "0e").double()
            # A normal scalar e3nn linear graph may have no stored tensors.
            model.readouts._compiled_main = torch.jit.script(torch.nn.Linear(1, 1).double())
        raw = BytesIO()
        torch.save(model, raw)
        cls.normal = raw.getvalue()
        raw = BytesIO()
        with patch.object(torch.jit, "save", _cuda_archive):
            torch.save(model, raw)
        cls.gpu = raw.getvalue()

    def test_inner_cuda_storage_moves_to_cpu_and_round_trips(self):
        import torch
        from e3nn import o3

        model, head = mace.load_native(BytesIO(self.gpu), "cpu", "default")
        self.assertEqual(head, "default")
        self.assertEqual(model.__codegen__, ["unrelated metadata"])
        self.assertIs(type(model.readouts), o3.Linear)
        weight = model.readouts._compiled_main.weight
        self.assertEqual((weight.device.type, weight.dtype), ("cpu", torch.float64))
        saved = BytesIO()
        torch.save(model, saved)
        saved.seek(0)
        restored = torch.load(saved, map_location="cpu", weights_only=False)
        self.assertTrue(torch.equal(weight, restored.readouts._compiled_main.weight))

    def test_error_does_not_leak_cpu_mapping(self):
        import torch

        original = torch.jit.load
        tls = getattr(torch.serialization, "_serialization_tls", None)
        if hasattr(tls, "map_location"):
            self.addCleanup(setattr, tls, "map_location", tls.map_location)
            tls.map_location = "meta"  # Simulate a caller's outer torch.load.
        with patch.object(torch.jit, "load", side_effect=RuntimeError("broken JIT")) as load:
            with self.assertRaisesRegex(RuntimeError, "broken JIT"):
                mace.load_native(BytesIO(self.gpu), "cpu")
            self.assertIs(torch.jit.load, load)
            if hasattr(tls, "map_location"):
                self.assertEqual(tls.map_location, "meta")
            load.side_effect = original
            torch.load(BytesIO(self.normal), weights_only=False)
            self.assertIsNone(load.call_args.kwargs.get("map_location"))
        self.assertIs(torch.jit.load, original)

    def test_other_thread_and_explicit_cuda_do_not_inherit_cpu_mapping(self):
        import torch

        entered, release = Event(), Event()
        original = torch.jit.load

        def pause_cpu(stream, map_location=None, **kwargs):
            if str(map_location) == "cpu":
                entered.set()
                self.assertTrue(release.wait(10))
            return original(stream, map_location=map_location, **kwargs)

        with patch.object(torch.jit, "load", pause_cpu), ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(mace.load_native, BytesIO(self.gpu), "cpu")
            try:
                self.assertTrue(entered.wait(10))
                self.assertIs(torch.jit.load, pause_cpu)
                other = torch.load(BytesIO(self.normal), weights_only=False)
                source = BytesIO(self.normal)
                with patch.object(torch, "load", return_value=other) as load:
                    mace.load_native(source, "cuda:1")
                    load.assert_called_once_with(source, map_location="cuda:1", weights_only=False)
            finally:
                release.set()
            future.result()

    def test_export_from_cuda_tagged_bytes(self):
        import torch
        from e3nn.util import jit

        # Supply only the wrapper metadata required by the exporter, without MACE inference.
        def wrap(model, head):
            self.assertEqual(model.readouts._compiled_main.weight.device.type, "cpu")
            wrapper = torch.nn.Module()
            wrapper.register_buffer("atomic_numbers", model.atomic_numbers)
            wrapper.register_buffer("r_max", model.r_max)
            wrapper.register_buffer("head", torch.tensor(model.heads.index(head)))
            return wrapper

        with TemporaryDirectory() as tmp, patch.dict(
            "sys.modules", {"mace.calculators": SimpleNamespace(LAMMPS_MACE=wrap)}
        ), patch.object(jit, "compile", torch.jit.script):
            src, out = Path(tmp) / "native.model", Path(tmp) / "export"
            src.write_bytes(self.gpu)
            result = mlip_tune.export_lammps(src, out, trusted_model_sha256=digest(src),
                                            interface="libtorch", accelerator="cpu", dtype="float64")
            self.assertEqual(result, json.loads((out / "export_manifest.json").read_text()))
            self.assertEqual(result["model_sha256"], digest(src))
            self.assertEqual(result["head"], "default")
            self.assertEqual(result["artifact_sha256"], digest(out / result["artifact"]))
            artifact = torch.jit.load(str(out / result["artifact"]), map_location="cpu")
            self.assertEqual(artifact.r_max.dtype, torch.float64)
