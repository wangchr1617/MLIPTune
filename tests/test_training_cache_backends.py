"""Optional forward and parameter-gradient parity on trusted CPU checkpoints."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from ase.build import bulk

from matris_workflow import training
from matris_workflow.backends import mace, matris


class RealGraphCacheTests(unittest.TestCase):
    def assert_cache_parity(self, fit, settings, weight, conversions):
        import torch

        a = bulk("Si", "diamond", a=5.43)
        b = a.copy()
        a.positions[1, 0] += 0.03
        b.positions[1, 2] -= 0.07
        frames = {"a": (a, None), "b": (b, None)}
        predictions = []
        counts = []

        def collect(frames, pairs, plan, outputs, named, evaluate, save, device):
            start = conversions.call_count
            rows = []
            for key, task in (("a", "ef"), ("b", "e"), ("a", "e"),
                              ("b", "ef"), ("a", "ef"), ("b", "ef")):
                energy, forces = evaluate(frames[key][0], task)
                loss = energy if forces is None else energy + forces.square().mean()
                gradients = torch.autograd.grad(loss, [param for _, param in named], allow_unused=True)
                self.assertTrue(any(grad is not None and grad.abs().max() > 0 for grad in gradients))
                self.assertTrue(torch.isfinite(energy))
                if forces is not None:
                    self.assertTrue(torch.isfinite(forces).all())
                if task == "ef":
                    self.assertIsNotNone(forces)
                    self.assertGreater(forces.abs().max().item(), 0)
                rows.append([None if value is None else value.detach().clone()
                             for value in (energy, forces, *gradients)])
            predictions.append(rows)
            counts.append(conversions.call_count - start)

        with patch.object(training, "optimize", collect):
            for enabled in (False, True):
                fit(frames, [], weight, settings, {"seed": 31, "graph_cache": enabled}, "readout", [])

        self.assertEqual(counts, [6, 2])
        maximum = {"energy_eV": 0., "force_eV_A": 0., "parameter_gradient": 0.}
        for expected, cached in zip(*predictions, strict=True):
            for index, (a, b) in enumerate(zip(expected, cached, strict=True)):
                if a is None or b is None:
                    self.assertIs(a, b)
                    continue
                torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
                key = ("energy_eV", "force_eV_A", "parameter_gradient")[min(index, 2)]
                maximum[key] = max(maximum[key], (a - b).abs().max().item())
        result = {
            "graphs_built_without_cache": counts[0],
            "graphs_built_with_cache": counts[1],
            "max_absolute_difference": maximum,
            "atol": 1e-7, "rtol": 1e-6,
        }
        if directory := os.environ.get("MLIPTUNE_CACHE_PARITY_REPORT"):
            Path(directory, self._testMethodName + ".json").write_text(json.dumps(result, indent=2) + "\n")

    @unittest.skipUnless(os.environ.get("MLIPTUNE_MATRIS_WEIGHT"), "set MLIPTUNE_MATRIS_WEIGHT for MatRIS parity")
    def test_matris(self):
        weight = os.environ["MLIPTUNE_MATRIS_WEIGHT"]
        settings = {"device": "cpu"}
        calc = matris.calculator(weight, settings)
        converter = calc.model.graph_converter
        with (patch.object(matris, "calculator", return_value=calc),
              patch.object(converter, "forward", wraps=converter.forward) as calls):
            self.assert_cache_parity(matris.fit, settings, weight, calls)

    @unittest.skipUnless(os.environ.get("MLIPTUNE_MACE_WEIGHT"), "set MLIPTUNE_MACE_WEIGHT for MACE parity")
    def test_mace(self):
        from mace import data

        weight = os.environ["MLIPTUNE_MACE_WEIGHT"]
        settings = {"device": "cpu", "head": os.environ.get("MLIPTUNE_MACE_HEAD", "Default")}
        calc = mace.calculator(weight, settings)
        with (patch.object(mace, "calculator", return_value=calc),
              patch.object(data.AtomicData, "from_config", wraps=data.AtomicData.from_config) as calls):
            self.assert_cache_parity(mace.fit, settings, weight, calls)
