"""Checks for the optional MatRIS energy, force, and stress path."""
import importlib.util
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator

from matris_workflow import training
from matris_workflow.backends import get_backend, matris


class StressTrainingTests(unittest.TestCase):
    def test_validate_stress_configuration_and_capabilities(self):
        self.assertTrue(get_backend("matris").supports_stress)
        self.assertTrue(get_backend("mace").supports_stress)
        self.assertNotIn("stress_weight", training.options("matris", {}))
        self.assertEqual(training.options("matris", {"stress_weight": 25.0})["stress_weight"], 25.0)
        for invalid in (True, -1, float("nan"), float("inf"), "5"):
            with (self.subTest(invalid=invalid),
                  self.assertRaisesRegex(ValueError, "stress_weight")):
                training.options("matris", {"stress_weight": invalid})
        self.assertEqual(training.options("mace", {"stress_weight": 1.0})["stress_weight"], 1.0)
        for mode in ("replay",):
            with (self.subTest(backend=mode), self.assertRaisesRegex(ValueError, "(?i)stress")):
                training.options(mode, {"stress_weight": 1.0})
            with (self.subTest(predictor=mode), self.assertRaisesRegex(ValueError, "(?i)stress")):
                training.predictor(mode, {"device": "cpu"}, "unused", stress=True)
        with patch.object(training, "build_calculator") as build:
            training.predictor("mace", {"device": "cpu"}, "trusted.model", stress=True)
            self.assertEqual(build.call_args.args[2]["task"], "efs")
        with self.assertRaisesRegex(ValueError, "task"):
            training.build_calculator("mace", "unused", {"device": "cpu", "task": "bad"})

    def test_predictor_returns_ase_voigt_and_keeps_existing_pair_interface(self):
        atoms = bulk("Si", "diamond", a=5.42)
        matrix = np.array([[1., .2, .3], [.2, 2., .4], [.3, .4, 3.]])
        calc = SinglePointCalculator(atoms, energy=-10., forces=np.zeros((2, 3)), stress=matrix)
        with patch.object(training, "build_calculator", return_value=calc) as build:
            ordinary = training.predictor("matris", {"device": "cpu"}, "starting.pth.tar")
            self.assertEqual(len(ordinary(atoms)), 2)
            efs = training.predictor("matris", {"device": "cpu"}, "starting.pth.tar", stress=True)
            energy, forces, stress = efs(atoms)
            self.assertEqual(energy, -10.)
            self.assertEqual(forces.shape, (2, 3))
            np.testing.assert_array_equal(stress, [1., 2., 3., .4, .3, .2])
            self.assertEqual(build.call_args.args[2]["task"], "efs")
            atoms.pbc = [True, True, False]
            with self.assertRaisesRegex(ValueError, "three-dimensional"):
                efs(atoms)

    def test_stress_contributes_to_worst_normalized_error(self):
        score = {"points": [{"force_mae": .1, "core_mae": .1, "radial": {}, "stress_mae": .08}],
                 "pairs": []}
        gates = {"pair_eV": .2, "force_eV_A": .2, "stress_eV_A3": .02}
        self.assertEqual(training.worst_normalized_error(score, gates), 4.)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is required for the gradient check")
    def test_stress_loss_changes_parameters_when_force_loss_is_zero(self):
        import torch

        atoms = bulk("Si", "diamond", a=5.42)
        parameter = torch.nn.Parameter(torch.tensor(.06, dtype=torch.float64))
        plan = training.plan("matris", ["si"], [], {"stress_weight": 100.0})
        label = {"forces": np.zeros((len(atoms), 3)), "stress": np.zeros(6),
                 "stress_unit": "eV/angstrom^3"}

        def predict(atoms, task):
            self.assertEqual(task, "efs")
            return parameter * 0., parameter * torch.zeros((len(atoms), 3)), parameter.repeat(6)

        receipt = training.optimize({"si": (atoms, label)}, [], plan, ["unused"],
                                    [("weight", parameter)], predict, lambda _: None, "cpu")
        self.assertLess(parameter.item(), .06)
        row, = receipt["epoch_history"]
        self.assertEqual(row["mean_weighted_force_mse"], 0.)
        self.assertAlmostEqual(row["mean_weighted_stress_mse"], .36)
        for malformed in ([], [0., 0., 0., 0., 0., float("inf")]):
            with self.assertRaisesRegex(ValueError, "stress"):
                training.optimize({"si": (atoms, dict(label, stress=malformed))}, [], plan,
                                  ["unused"], [("weight", parameter)], predict, lambda _: None, "cpu")


@unittest.skipUnless(os.environ.get("MLIPTUNE_MATRIS_WEIGHT"), "set MLIPTUNE_MATRIS_WEIGHT for real EFS parity")
class MatRISStressParityTests(unittest.TestCase):
    def test_real_efs_cache_and_stress_only_backpropagation(self):
        import torch

        checkpoint = os.environ["MLIPTUNE_MATRIS_WEIGHT"]
        settings = {"device": "cpu"}
        calc = matris.calculator(checkpoint, dict(settings, task="efs"))
        structures = {}
        for key, volume_ratio, shear, displacement in (
                ("a", .97, .020, .021), ("b", 1.04, -.014, -.038)):
            atoms = bulk("Si", "diamond", a=5.43)
            deform = np.eye(3) * volume_ratio ** (1 / 3)
            deform[0, 1] = deform[1, 0] = shear / 2
            atoms.set_cell(atoms.cell @ deform, scale_atoms=True)
            atoms.positions[1, 0] += displacement
            structures[key] = (atoms, None)
        converter = calc.model.graph_converter
        group_predictions, counts = [], []

        def collect(frames, pairs, plan, outputs, named, evaluate, save, device):
            start = calls.call_count
            readings = []
            for key, kind in (("a", "stress"), ("b", "joint"), ("a", "joint"), ("b", "stress")):
                energy, forces, stress = evaluate(frames[key][0], "efs")
                stress_loss = (stress - stress.new_tensor([.03, .02, .01, .005, .0, -.002])).square().mean()
                loss = stress_loss if kind == "stress" else energy.square() + forces.square().mean() + stress_loss
                derivatives = torch.autograd.grad(loss, [param for _, param in named], allow_unused=True)
                self.assertTrue(all(derivative is None or torch.isfinite(derivative).all()
                                    for derivative in derivatives))
                self.assertGreater(max(float(d.abs().max()) for d in derivatives if d is not None), 1e-8)
                readings.append((kind, tuple(value.detach().clone() if value is not None else None
                                             for value in (energy, forces, stress, *derivatives))))
            group_predictions.append(readings)
            counts.append(calls.call_count - start)

        with (patch.object(training, "optimize", collect),
              patch.object(matris, "calculator", return_value=calc),
              patch.object(converter, "forward", wraps=converter.forward) as calls):
            for enabled in (False, True):
                matris.fit(structures, [], checkpoint, settings, {"seed": 31, "graph_cache": enabled},
                           "readout", [])

        self.assertEqual(counts, [4, 2])
        maximum = dict.fromkeys(("energy_eV", "force_eV_A", "stress_eV_A3", "parameter_gradient"), 0.)
        pure_stress_gradient = 0.
        for (kind, expected), (_, cached) in zip(*group_predictions, strict=True):
            for index, (a, b) in enumerate(zip(expected, cached, strict=True)):
                if a is None or b is None:
                    self.assertIs(a, b)
                    continue
                torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
                metric = tuple(maximum)[min(index, 3)]
                maximum[metric] = max(maximum[metric], float((a - b).abs().max()))
                if kind == "stress" and index >= 3:
                    pure_stress_gradient = max(pure_stress_gradient, float(a.abs().max()))

        ase_matched = {}
        for key, (_, values) in zip(("a", "b"), group_predictions[0][:2], strict=True):
            atoms = structures[key][0].copy()
            atoms.calc = calc
            prediction = (atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress())
            for name, trained, expected in zip(tuple(maximum)[:3], values[:3], prediction, strict=True):
                np.testing.assert_allclose(trained, expected, rtol=1e-6, atol=1e-7)
                ase_matched[name] = max(ase_matched.get(name, 0.), float(np.abs(trained.numpy() - expected).max()))

        if directory := os.environ.get("MLIPTUNE_STRESS_REPORT"):
            result = {"graphs_built_without_cache": counts[0], "graphs_built_with_cache": counts[1],
                      "max_absolute_difference": maximum, "max_ase_inference_difference": ase_matched,
                      "max_pure_stress_parameter_gradient": pure_stress_gradient, "atol": 1e-7, "rtol": 1e-6}
            Path(directory, "real-matris-efs.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    unittest.main()
