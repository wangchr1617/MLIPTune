from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from matris_workflow import training


class TrainingPlanTests(unittest.TestCase):
    def test_equal_budget_schedule_and_legacy_defaults(self):
        pair = {"anchor": "a", "target": "b"}
        default = training.plan("matris", ["a", "b"], [pair], {})
        self.assertEqual(default["profiles"], ["last_block"])
        settings = {"profiles": ["readout", "full"], "epochs": 2, "seed": 12}
        plan = training.plan("matris", ["a", "b"], [pair], settings)
        self.assertEqual(plan["profiles"], ["readout", "full"])
        self.assertEqual(plan["updates_per_profile"], 6)
        self.assertEqual(plan["total_updates"], 12)
        self.assertEqual(plan["schedule"], training.plan("matris", ["a", "b"], [pair], settings)["schedule"])
        for epoch in plan["schedule"]:
            self.assertCountEqual(epoch["force_order"], ["a", "b"])
            self.assertEqual(epoch["pair_order"], [0])
        with self.assertRaisesRegex(ValueError, "profile"):
            training.plan("matris", ["a", "b"], [pair], {"profiles": ["bad"]})

    def test_only_development_admitted_candidates_can_be_selected(self):
        scored = [
            {"profile": "last_block", "epoch": 1, "admitted": False, "worst_normalized_error": 0.11},
            {"profile": "readout", "epoch": 1, "admitted": True, "worst_normalized_error": 0.7},
            {"profile": "readout", "epoch": 2, "admitted": True, "worst_normalized_error": 0.4},
        ]
        self.assertEqual(training.select_candidate(scored), scored[2])
        self.assertEqual(training.select_candidate(scored[:1]), scored[0])

    def test_worst_normalized_error_exposes_local_failure(self):
        score = {"pairs": [{"error": -.15}],
                 "points": [{"force_mae": .03, "core_mae": .09,
                             "radial": {"bridge": {"error": -.3}}}]}
        gates = {"pair_eV": .15, "force_eV_A": .15, "directional_eV_A": .15}
        self.assertEqual(training.worst_normalized_error(score, gates), 2.0)



@unittest.skipUnless(find_spec("torch") and find_spec("pymatgen"),
                     "optional CPU optimizer dependencies are unavailable")
class ConservativeOptimizerTests(unittest.TestCase):
    def test_readout_and_full_follow_one_schedule_and_save_each_epoch(self):
        import torch
        from ase import Atoms
        from torch import nn
        from types import SimpleNamespace

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = {"num_layers": 2, "pairwise_cutoff": 3}
                self.is_intensive = False
                self.backbone = nn.Parameter(torch.tensor(1.))
                self.readout_norm = nn.Linear(1, 1, bias=False)
                self.energy_head = nn.Linear(1, 1, bias=False)
                self.interaction_block = nn.ModuleList([nn.Linear(1, 1, bias=False) for _ in range(2)])
                with torch.no_grad():
                    for parameter in self.parameters():
                        parameter.fill_(1.)

            def graph_converter(self, structure, *, cart_coords, **kwargs):
                return torch.tensor(cart_coords, dtype=torch.float32, requires_grad=True)

            def forward(self, graphs, *, task, **kwargs):
                pos = graphs[0]
                scale = sum(p.sum() for p in self.parameters())
                energy = scale * pos.square().sum() / 2
                result = {"e": [energy]}
                if task == "ef":
                    result["f"] = [-torch.autograd.grad(energy, pos, create_graph=True)[0]]
                return result

        atoms = [Atoms("H", positions=[[x, 0, 0]], cell=[8, 8, 30], pbc=[True, True, False])
                 for x in (1, 2)]
        frames = {"a": (atoms[0], {"energy": 1., "forces": [[-2., 0., 0.]]}),
                  "b": (atoms[1], {"energy": 4., "forces": [[-4., 0., 0.]]})}
        pairs = [{"anchor": "a", "target": "b"}]
        plan = training.plan("matris", list(frames), pairs,
                             {"profiles": ["readout", "full"], "epochs": 2, "lr": .01})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for profile in plan["profiles"]:
                outputs = [root / f"{profile}-{epoch}.pth.tar" for epoch in (1, 2)]
                with patch.object(training, "calculator", return_value=SimpleNamespace(model=Model())):
                    receipt = training.fit_matris(frames, pairs, "fixture", {"device": "cpu"},
                                                  plan, profile, outputs)
                self.assertEqual([entry["force_updates"] for entry in receipt["epoch_history"]], [2, 2])
                self.assertEqual([entry["pair_updates"] for entry in receipt["epoch_history"]], [1, 1])
                first, last = [torch.load(path, map_location="cpu")["state_dict"] for path in outputs]
                self.assertFalse(torch.equal(first["energy_head.weight"], last["energy_head.weight"]))
                self.assertEqual("backbone" in receipt["parameter_names"], profile == "full")
                self.assertEqual(torch.equal(last["backbone"], torch.tensor(1.)), profile == "readout")
