"""Loss configuration, optimizer diagnostics, and memory policy regression tests."""
from importlib.util import find_spec
import os
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
from ase import Atoms

from matris_workflow import training


class TrainingSettingsTests(TestCase):
    def test_legacy_defaults_and_explicit_memory_modes(self):
        defaults = training.options("matris", {})
        self.assertEqual(defaults["memory_mode"], "cpu_offload")
        self.assertEqual(defaults["loss_normalization"], "none")
        self.assertEqual(defaults["loss_type"], "mse")
        for mode in ("gpu", "checkpoint", "cpu_offload"):
            self.assertEqual(training.options("matris", {"memory_mode": mode})["memory_mode"], mode)
        with self.assertRaisesRegex(ValueError, "memory_mode"):
            training.options("matris", {"memory_mode": "auto"})
        with self.assertRaisesRegex(ValueError, "checkpoint.*MatRIS"):
            training.options("mace", {"memory_mode": "checkpoint"})

    def test_training_plan_reports_explicit_physical_scales(self):
        settings = {
            "loss_normalization": "gates", "loss_type": "huber", "huber_delta": 0.5,
            "energy_weight": 1., "pair_weight": 1., "stress_weight": 1.,
        }
        gates = {"force_eV_A": 0.2, "energy_eV_per_atom": 0.3, "pair_eV": 0.4, "stress_eV_A3": 0.5}
        plan = training.plan("matris", ["si"], [], settings, gates=gates)
        self.assertEqual(plan["loss_scales"], {"force": 0.2, "energy": 0.3, "pair": 0.4, "stress": 0.5})
        self.assertEqual(plan["huber_delta"], 0.5)
        for key in gates:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                training.options("matris", settings, gates={k: v for k, v in gates.items() if k != key})
        with self.assertRaisesRegex(ValueError, "huber_delta"):
            training.options("matris", {"loss_type": "huber", "huber_delta": 0.})


@skipUnless(find_spec("torch"), "optional Torch runtime is unavailable")
class TrainingDiagnosticsTests(TestCase):
    def test_loss_contributions_and_host_timing(self):
        import torch

        atom = Atoms("Si", pbc=True, cell=(5., 5., 5.))
        parameter = torch.nn.Parameter(torch.tensor(0., dtype=torch.float64))
        frames = {"si": (atom, {
            "energy": 0., "forces": np.zeros((1, 3)), "stress": np.zeros(6),
            "stress_unit": "eV/angstrom^3",
        })}

        def evaluate(atoms, task):
            energy = parameter + 0.2
            if task == "e":
                return energy, None
            return energy, (parameter + 0.1).expand(1, 3), (parameter + 0.01).expand(6)

        plan = training.plan("matris", list(frames), [],
                             {"loss_normalization": "gates", "loss_type": "huber", "huber_delta": 1.0,
                              "energy_weight": 1., "stress_weight": 1., "pair_weight": 0.,
                              "energy_alignment": "e0", "energy_e0": {"Si": 0.}},
                             gates={"energy_eV_per_atom": 0.1, "force_eV_A": 0.05, "stress_eV_A3": 0.005})
        result = training.optimize(frames, [], plan, [None], [("weight", parameter)],
                                   evaluate, lambda path: None, "cpu")
        row, = result["epoch_history"]
        for term in ("energy", "force", "stress"):
            self.assertAlmostEqual(row["weighted_loss"][term], 1.5)
            self.assertAlmostEqual(row["weighted_loss_fraction"][term], 1 / 3)
        self.assertNotIn("mean_weighted_force_mse", row)
        self.assertNotIn("peak_cuda_allocated_bytes", row)
        self.assertGreater(row["peak_host_rss_bytes"], 0)
        self.assertGreater(row["epoch_training_seconds"], 0.)
        self.assertEqual(row["epoch_training_seconds"], row["optimizer_seconds_per_step"])

    def test_offload_only_used_when_policy_requests_it_on_cuda(self):
        import torch

        with patch.object(torch.autograd.graph, "save_on_cpu") as saved:
            for device, mode in (("cuda:1", "gpu"), ("cuda", "checkpoint"), ("cpu", "cpu_offload")):
                with training.saved_tensor_context(device, mode):
                    pass
            saved.assert_not_called()
            self.assertIs(training.saved_tensor_context("cuda", "cpu_offload"), saved.return_value)
            saved.assert_called_once_with(pin_memory=True)


@skipUnless(os.environ.get("MLIPTUNE_MATRIS_WEIGHT"),
            "set MLIPTUNE_MATRIS_WEIGHT for real activation checkpoint parity")
class MatRISCheckpointParityTests(TestCase):
    def test_force_and_stress_parameter_gradients_match_eager_on_public_silicon(self):
        import torch
        from ase.build import bulk

        from matris_workflow.backends import matris

        atoms = bulk("Si", "diamond", a=5.4)
        atoms.positions[1, 0] += 0.03
        frames = {"si": (atoms, {})}
        values = {}
        checkpoint = os.environ["MLIPTUNE_MATRIS_WEIGHT"]

        def collect(frames, pairs, plan, outputs, named, evaluate, save, device):
            for task in ("ef", "efs"):
                result = evaluate(frames["si"][0], task)
                force_loss = result[1].square().mean()
                loss = force_loss if task == "ef" else force_loss + result[2].square().mean()
                gradients = torch.autograd.grad(loss, [param for _, param in named], allow_unused=True)
                numeric = [tensor.detach() for tensor in (*result, *gradients) if tensor is not None]
                self.assertTrue(all(bool(torch.isfinite(tensor).all()) for tensor in numeric))
                self.assertGreater(max(float(d.abs().max()) for d in gradients if d is not None), 1e-8)
                values[plan["memory_mode"], task] = numeric

        with patch.object(training, "optimize", collect):
            for mode in ("cpu_offload", "checkpoint"):
                matris.fit(frames, [], checkpoint, {"device": "cpu"},
                           {"seed": 31, "memory_mode": mode}, "readout", [])

        for task in ("ef", "efs"):
            for eager, checkpointed in zip(values["cpu_offload", task], values["checkpoint", task], strict=True):
                torch.testing.assert_close(checkpointed, eager, atol=1e-7, rtol=1e-5)
