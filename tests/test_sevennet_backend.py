"""SevenNet profiles and trust are testable without a training environment."""
import io
import json
import os
from contextlib import redirect_stderr
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from matris_workflow import training
from matris_workflow.backends import get_backend, validate_model
from matris_workflow.manifest import digest
from mlip_tune import IntegrityError, TrustPolicy


class _Parameter:
    def __init__(self, learnable=True):
        self.requires_grad = learnable
        self.value = np.arange(4, dtype=np.float32)

    def numel(self):
        return self.value.size

    def requires_grad_(self, flag):
        self.requires_grad = flag


class _Network:
    def __init__(self):
        self.weights = {name + ".weight": _Parameter() for name in (
            "onehot_to_feature_x", "0_convolution", "1_convolution", "1_self_interaction_2",
            "reduce_input_to_hidden", "reduce_hidden_to_energy",
        )}
        self.weights["rescale_atomic_energy.shift"] = _Parameter(False)

    def named_parameters(self):
        return self.weights.items()


class SevenNetContract(unittest.TestCase):
    def test_profiles_are_declared_and_reported_before_updates(self):
        spec = get_backend("sevennet")
        self.assertEqual(spec.suffix, ".pth")
        self.assertTrue(spec.supports_stress)
        self.assertEqual(spec.profiles, ("readout", "last_interaction", "full"))
        for profile, count in zip(spec.profiles, (2, 4, 6), strict=True):
            model = _Network()
            log = io.StringIO()
            initial = {k: v.value.tobytes() for k, v in model.named_parameters()}
            with redirect_stderr(log):
                named, report = spec.load().trainable_parameters(model, profile)
            self.assertEqual(json.loads(log.getvalue()), report)
            self.assertEqual(report["trainable_parameters"], count * 4)
            self.assertAlmostEqual(report["trainable_fraction"], count / 7)
            self.assertEqual(set(report["trainable_layers"]), {k.split(".")[0] for k, _ in named})
            for _, p in named:
                p.value += 1
            for name, p in model.named_parameters():
                self.assertEqual(initial[name] == p.value.tobytes(), not p.requires_grad)
            self.assertFalse(model.weights["rescale_atomic_energy.shift"].requires_grad)
            if profile == "last_interaction":
                self.assertFalse(model.weights["0_convolution.weight"].requires_grad)
                self.assertTrue(model.weights["1_convolution.weight"].requires_grad)
        with self.assertRaisesRegex(ValueError, "last_block"):
            spec.load().trainable_parameters(_Network(), "last_block")
        with self.assertRaisesRegex(ValueError, "MACE"):
            validate_model("sevennet", {"head": "Default", "device": "cpu"})
        self.assertEqual(training.options("sevennet", {})["profiles"], ["readout"])

    def test_trust_precedes_optional_imports_and_checkpoint_deserialization(self):
        runtime = get_backend("sevennet").load()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "untrusted.pth"
            path.write_bytes(b"must never reach torch.load")
            with TrustPolicy().activate(), self.assertRaisesRegex(IntegrityError, "approval"):
                runtime.calculator(path, {"device": "cpu"})
            with TrustPolicy(model_sha256="0" * 64).activate(), self.assertRaisesRegex(IntegrityError, "SHA"):
                runtime.calculator(path, {"device": "cpu"})
            with TrustPolicy(model_root=tmp).activate(), self.assertRaisesRegex(IntegrityError, "read-only"):
                runtime.calculator(path, {"device": "cpu"})

    def test_modal_matches_native_map_and_locked_fine_tune(self):
        from matris_workflow.backends.sevennet import modal_binding

        mapping = {"PBE": 1, "R2SCAN": 0}
        self.assertEqual(modal_binding(mapping, "PBE"), "PBE")
        self.assertIsNone(modal_binding(None, None))
        for args in [(mapping, None), (mapping, "pbe"), (mapping, "SCAN"), (None, "PBE"),
                     (mapping, "PBE", "R2SCAN"), ({"PBE": 1, "R2SCAN": 1}, "PBE")]:
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "modal"):
                modal_binding(*args)
        for backend, value in (("mace","PBE"),("matris","PBE"),("sevennet",""),("sevennet"," a"),
                               ("sevennet", None),("sevennet", ["PBE"])):
            with self.subTest(backend=backend, value=value), self.assertRaisesRegex(ValueError, "modal"):
                validate_model(backend,dict(device="cpu",modal=value))

    def test_modal_layers_and_fixed_weights_are_reported(self):
        from types import SimpleNamespace
        model = _Network()
        model.modal_map = {"PBE":0, "R2SCAN":1}
        model.named_modules = lambda: [(k.split(".")[0], SimpleNamespace(num_modalities=2))
                                      for k in ("1_self_interaction_2.weight","reduce_input_to_hidden.weight")]
        old = {k:v.value.tobytes() for k,v in model.named_parameters()}
        named, report = get_backend("sevennet").load().trainable_parameters(model,"readout",modal="PBE")
        self.assertEqual(report["modal"],"PBE")
        self.assertEqual(report["trainable_modal_layers"],["reduce_input_to_hidden"])
        self.assertEqual(report["frozen_modal_layers"],["1_self_interaction_2"])
        for _, p in named:
            p.value += 1
        for k, param in model.named_parameters():
            self.assertEqual(param.value.tobytes()!=old[k],bool(param.requires_grad))

    def test_stress_matches_ase_sign_and_order(self):
        stress = np.arange(1, 7, dtype=float)
        np.testing.assert_array_equal(get_backend("sevennet").load().ase_stress(stress), [-1,-2,-3,-5,-6,-4])


def checkpoint(multi=False):
    import sevenn
    root = Path(sevenn.__file__).parent / "pretrained_potentials"
    if multi:
        return root / "SevenNet_MF_0/checkpoint_sevennet_mf_0.pth"
    return root / "SevenNet_0__11Jul2024/checkpoint_sevennet_0.pth"


@unittest.skipUnless(find_spec("sevenn"), "requires the sevennet extra")
class SevenNetReal(unittest.TestCase):
    def check_fine_tune(self, settings):
        import torch
        from ase.build import bulk
        from sevenn.calculator import SevenNetCalculator

        path = checkpoint("modal" in settings)
        runtime = get_backend("sevennet").load()
        atoms = bulk("Si", "diamond", a=5.45)
        atoms.positions[0] += [.12, .04, .02]
        before = SevenNetCalculator(model=str(path), device="cpu", modal=settings.get("modal"))
        atoms.calc = before
        target = dict(forces=(atoms.get_forces() + .002).tolist(), energy=atoms.get_potential_energy() + .01,
                      stress=atoms.get_stress().tolist(), stress_unit="eV/angstrom^3")
        plan = training.plan("sevennet", ["si"], [], dict(profiles=["readout"], epochs=1, seed=13,
                             energy_weight=1., stress_weight=1.), gates={"stress_eV_A3": .1})
        with TemporaryDirectory() as tmp, TrustPolicy(model_sha256=digest(path)).activate():
            out = Path(tmp) / "tuned.pth"
            result = runtime.fit({"si": (atoms, target)}, [], path, settings, plan, "readout", [out])
            self.assertEqual(result["epoch_history"][0]["force_updates"], 1)
            from matris_workflow.trust import record_candidate
            record_candidate(path, out)
            if "modal" in settings:
                self.assertEqual(result["modal"], settings["modal"])
                self.assertTrue(result["trainable_modal_layers"])
                with self.assertRaisesRegex(ValueError, "bound to modal"):
                    runtime.calculator(out, dict(settings, modal="R2SCAN"))
            after = runtime.calculator(out, dict(settings, device="cpu"))
            changed = []
            for name, tensor in before.model.state_dict().items():
                other = after.model.state_dict()[name]
                if tensor.detach().cpu().numpy().tobytes() != other.detach().cpu().numpy().tobytes():
                    changed.append(name)
            self.assertTrue(changed)
            self.assertTrue(set(changed).issubset(result["parameter_names"]), changed)
            states = torch.load(out, weights_only=False)["model_state_dict"]
            self.assertEqual({t.device.type for t in states.values()}, {"cpu"})
            atoms.calc = after
            self.assertTrue(np.isfinite(atoms.get_forces()).all())
            self.assertTrue(np.isfinite(atoms.get_stress()).all())

    def test_real_efs_readout_preserves_frozen_weights(self):
        self.check_fine_tune(dict(device=os.getenv("MLIPTUNE_TEST_DEVICE", "cpu"), task="efs"))

    def test_real_mf_efs_readout_keeps_frozen_bytes(self):
        self.check_fine_tune(dict(device=os.getenv("MLIPTUNE_TEST_DEVICE", "cpu"), task="efs", modal="PBE"))
