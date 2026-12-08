import math
from importlib.util import find_spec
import unittest

import numpy as np
from ase import Atoms

from matris_workflow import training


class TrainingEnginePlanTests(unittest.TestCase):
    def test_accumulation_and_alignment_settings_are_visible_in_plan(self):
        pairs = [{"anchor": "a", "target": "b"}] * 3
        settings = {
            "grad_accum_steps": 2, "epochs": 3, "lr_schedule": "cosine",
            "weight_decay": 0.0001, "energy_weight": 0.1, "energy_alignment": "e0",
            "energy_e0": {"Si": 75.0}, "graph_cache": False,
        }
        plan = training.plan("mace", ["a", "b", "c"], pairs, settings)
        self.assertEqual(plan["batch_size"], 2)
        self.assertEqual(plan["updates_per_profile"], 12)
        self.assertEqual(plan["lr_schedule"], "cosine")
        self.assertEqual(plan["weight_decay"], 0.0001)
        self.assertEqual(plan["energy_e0"], {"Si": 75.0})
        self.assertEqual(plan["energy_weight"], 0.1)
        self.assertFalse(plan["graph_cache"])
        self.assertTrue(all(len(epoch["force_order"]) == 3 for epoch in plan["schedule"]))

    def test_direct_energy_can_disable_existing_pair_updates(self):
        pairs = [{"anchor": "a", "target": "b"}]
        plan = training.plan("matris", ["a", "b"], pairs,
                             {"batch_size": 2, "pair_weight": 0., "energy_weight": 0.1})
        self.assertEqual(plan["updates_per_profile"], 1)
        self.assertEqual(plan["energy_pairs"], 1)
        self.assertEqual(plan["schedule"][0]["pair_order"], [])

    def test_generic_system_can_omit_directional_error_gate(self):
        score = {"pairs": [], "points": [{"force_mae": 0.05, "core_mae": 0.07}]}
        self.assertAlmostEqual(training.worst_normalized_error(score, {"force_eV_A": 0.1, "pair_eV": 0.1}),
                               0.7)

    def test_reject_conflicting_or_unsupported_options(self):
        for settings in (
            {"batch_size": 2, "grad_accum_steps": 3},
            {"batch_size": 0}, {"batch_size": True}, {"lr_schedule": "decay"},
            {"weight_decay": -1}, {"energy_weight": float("inf")}, {"graph_cache": 1},
            {"energy_alignment": "e0", "energy_e0": {"Si": "75.0"}},
            {"energy_weight": 1, "energy_alignment": "none"},
            {"energy_weight": 1, "energy_alignment": "mean", "energy_e0": {"Si": 1.0}},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                training.plan("mace", ["a", "b"], [], settings)


@unittest.skipUnless(find_spec("torch"), "optional Torch runtime is unavailable")
class TrainingEngineTests(unittest.TestCase):
    def test_cached_inputs_are_fresh_across_backward_passes(self):
        import torch

        atoms = Atoms("Si")
        count = 0
        parameter = torch.tensor(3.0, requires_grad=True)

        def build(atoms, head):
            nonlocal count
            count += 1
            return {"positions": torch.tensor([1.0, 2.0]), "head": head}

        def copy(graph):
            return training.clone_graph_tensors(graph, "cpu")

        for enabled, expected_count in ((False, 3), (True, 2)):
            count = 0
            lookup = training.graph_lookup(build, copy, enabled)
            scores = []
            for head in ("target", "replay", "target"):
                parameter.grad = None
                graph = lookup(atoms, head)
                positions = graph["positions"].requires_grad_(True)
                energy = parameter * positions.square().sum()
                forces = -torch.autograd.grad(energy, positions, create_graph=True)[0]
                (energy.square() + forces.square().sum()).backward()
                scores.append((energy.item(), forces.detach().tolist(), parameter.grad.item()))
                self.assertEqual(graph["head"], head)
                with torch.no_grad():
                    positions.zero_()
            self.assertEqual(count, expected_count)
            if enabled:
                self.assertEqual(scores, uncached)
            else:
                uncached = scores

    def test_accumulation_uses_mean_gradient_and_cosine_per_optimizer_step(self):
        import torch

        parameter = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
        atom = Atoms("Si")
        frames = {str(i): (atom, {"energy": 0., "forces": [[float(i), 0., 0.]]})
                  for i in range(1, 4)}
        plan = training.plan("matris", list(frames), [],
                             {"batch_size": 2, "epochs": 2, "lr": 0.05,
                              "weight_decay": 0.005, "lr_schedule": "cosine"})
        saved = []

        def evaluate(atoms, task):
            return parameter, parameter.expand(1, 3)

        report = training.optimize(frames, [], plan, [1, 2], [("scale", parameter)],
                                   evaluate, lambda _: saved.append(parameter.item()), "cpu")

        reference = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
        optimizer = torch.optim.Adam([reference], lr=0.05, weight_decay=0.005)
        expected = []
        steps = 0
        for epoch in plan["schedule"]:
            order = epoch["force_order"]
            for start in range(0, len(order), 2):
                optimizer.zero_grad(set_to_none=True)
                labels = torch.tensor([frames[key][1]["forces"] for key in order[start:start + 2]],
                                      dtype=torch.float64)
                (reference - labels).square().mean().backward()
                torch.nn.utils.clip_grad_norm_([reference], 10, error_if_nonfinite=True)
                lr = 0.05 * (1 + math.cos(math.pi * steps / 4)) / 2
                optimizer.param_groups[0]["lr"] = lr
                optimizer.step()
                steps += 1
            expected.append(reference.item())
        np.testing.assert_allclose(saved, expected, rtol=0, atol=1e-14)
        self.assertEqual([epoch["force_updates"] for epoch in report["epoch_history"]], [2, 2])

    def test_absolute_energy_aligns_each_frame_per_atom_without_an_energy_pair(self):
        import torch

        parameter = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        frames = {"one": (Atoms("Si", positions=[[1, 0, 0]]), {"energy": 2., "forces": [[0., 0., 0.]]}),
                  "two": (Atoms("SiSi", positions=[[3, 0, 0], [3, 0, 0]]),
                          {"energy": 12., "forces": np.zeros((2, 3))})}

        def evaluate(atoms, task):
            num = len(atoms)
            energy = (atoms.positions[0, 0] * parameter + 80.) * num
            return energy, parameter * torch.zeros((num, 3), dtype=torch.float64)

        for settings, expected_offset, expected_mse in (
            ({"energy_alignment": "mean"}, 78.0, 1.),
            ({"energy_alignment": "e0"}, 78.0, 1.),
            ({"energy_alignment": "e0", "energy_e0": {"Si": 76.}}, 76., 5.),
        ):
            with self.subTest(settings=settings):
                with torch.no_grad():
                    parameter.fill_(1.0)
                plan = training.plan("matris", list(frames), [], dict(
                    settings, energy_weight=0.2, batch_size=2, lr=0.1,
                ))
                report = training.optimize(frames, [], plan, [None], [("scale", parameter)],
                                           evaluate, lambda _: None, "cpu")
                offset = report["energy_alignment"]["offsets"]["default"]
                self.assertAlmostEqual(offset.get("eV_per_atom", offset.get("e0", {}).get("Si")),
                                       expected_offset)
                self.assertAlmostEqual(report["epoch_history"][0]["mean_weighted_energy_per_atom_mse"],
                                       expected_mse * 0.2)
                self.assertNotEqual(parameter.item(), 1.0)
                self.assertEqual(report["epoch_history"][0]["pair_updates"], 0)
