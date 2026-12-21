"""Exercise real stress, force derivatives and isotropic MTK with the same MACE checkpoint."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from ase.build import bulk

from matris_workflow import samplers, training
from matris_workflow.backends import mace
from matris_workflow.manifest import write_geometry


@unittest.skipUnless(os.environ.get("MLIPTUNE_MACE_WEIGHT"), "real MACE model required")
class MaceEFSTests(unittest.TestCase):
    def setUp(self):
        self.weight = os.environ["MLIPTUNE_MACE_WEIGHT"]
        self.settings = dict(device="cpu", task="efs")
        self.calc = training.build_calculator("mace", self.weight, self.settings)
        self.assertEqual(self.calc.head, os.environ.get("MLIPTUNE_MACE_HEAD", "default"))
        self.atoms = bulk("Si", "diamond", a=5.43, cubic=True)
        self.atoms.set_cell(np.diag([5.465, 5.39, 5.51]), scale_atoms=True)
        self.atoms.rattle(stdev=.055, seed=34091)
        self.atoms.wrap()
        self.atoms.new_array("atom_id", np.arange(len(self.atoms)) + 1)
        self.atoms.calc = self.calc

    def report(self, name, **data):
        if directory := os.environ.get("MLIPTUNE_STRESS_REPORT"):
            Path(directory, name + ".json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

    def test_six_engineering_strain_finite_differences(self):
        step = 1.e-5
        sigma = self.atoms.get_stress()
        self.assertGreater(np.min(np.abs(sigma)), 1.e-7)
        self.assertGreater(np.max(np.abs(sigma[3:])), 1.e-5)
        derivatives = []
        for i, j in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)):
            strain = np.zeros((3, 3))
            strain[i, j] += .5 * step
            strain[j, i] += .5 * step
            energies = []
            for sign in (1., -1.):
                atoms = self.atoms.copy()
                atoms.calc = self.calc
                atoms.set_cell(atoms.cell @ (np.eye(3) + sign * strain), scale_atoms=True)
                energies.append(atoms.get_potential_energy())
            derivatives.append((energies[0] - energies[1]) / (2 * step * self.atoms.get_volume()))
        difference = np.abs(derivatives - sigma)
        self.report("mace-strain", stress_eV_A3=sigma.tolist(), finite_difference=derivatives,
                    abs_error=difference.tolist(), strain=step)
        self.assertLess(max(difference), 1.e-4)

    def test_ase_cache_pure_stress_gradient_and_batched_update(self):
        import torch
        from mace import data
        alternate = self.atoms.copy()
        alternate.set_cell(alternate.cell * .987, scale_atoms=True)
        frames, expected = {}, {}
        delta = np.array([.013, -.018, .032, -.01, .003, .007])
        for key, atoms in zip("ab", (self.atoms, alternate), strict=True):
            atoms.calc = self.calc
            expected[key] = (atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress())
            frames[key] = (atoms, dict(forces=atoms.get_forces(), stress=atoms.get_stress() + delta,
                                       stress_unit="eV/angstrom^3"))
        options = dict(profiles=["readout"], stress_weight=100., batch_size=2)
        plan = training.plan("mace", list(frames), [], options)
        all_gradients, counts = [], []
        maximum = np.zeros(3)

        def collect(frames, pairs, plan, outputs, named, evaluate, save, device):
            start = calls.call_count
            gradients = []
            for key in "aba":
                prediction = evaluate(frames[key][0], "efs")
                for i, value in enumerate(prediction):
                    error = abs(value.detach().cpu().numpy() - expected[key][i])
                    maximum[i] = max(maximum[i], np.max(error))
                    np.testing.assert_allclose(value.detach(), expected[key][i], atol=1.e-7, rtol=1.e-6)
                stress = prediction[2]
                self.assertEqual(tuple(stress.shape), (6,))
                loss = (stress - stress.new_tensor(frames[key][1]["stress"])).square().mean()
                derivatives = torch.autograd.grad(loss, [p for _, p in named], allow_unused=True)
                grad = torch.cat([value.flatten() for value in derivatives if value is not None])
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().max().item(), 1.e-9)
                gradients.append(grad)
            counts.append(calls.call_count - start)
            all_gradients.append(torch.stack(gradients))

        with (patch.object(training, "optimize", collect), patch.object(mace, "calculator", return_value=self.calc),
              patch.object(data.AtomicData, "from_config", wraps=data.AtomicData.from_config) as calls):
            for cache in (False, True):
                mace.fit(frames, [], self.weight, self.settings, dict(plan, graph_cache=cache), "readout", [])
        self.assertEqual(counts, [3, 2])
        torch.testing.assert_close(*all_gradients, atol=1.e-8, rtol=1.e-6)
        before = [p.detach().clone() for p in self.calc.models[0].readouts.parameters()]
        with TemporaryDirectory() as directory, patch.object(mace, "calculator", return_value=self.calc):
            candidate = Path(directory) / "candidate.model"
            result = mace.fit(frames, [], self.weight, self.settings, plan, "readout", [candidate])
            after = mace.calculator(candidate, self.settings).models[0].readouts
            change = max((p.detach() - old).abs().max().item()
                         for p, old in zip(after.parameters(), before, strict=True))
        self.assertGreater(change, 0)
        row, = result["epoch_history"]
        self.assertEqual(row["force_updates"], 1)
        self.assertLess(row["mean_weighted_force_mse"], 1.e-13)
        self.assertAlmostEqual(row["mean_weighted_stress_mse"], float(np.mean(delta**2) * 100), places=7)
        self.report("mace-training", max_ase_delta=maximum.tolist(), max_stress_gradient=all_gradients[0].abs().max().item(),
                    max_cache_gradient_delta=(all_gradients[0] - all_gradients[1]).abs().max().item(),
                    max_readout_update=change, graphs_built=counts, epoch=row)

    def test_npt_resume_with_frozen_cell_and_rng(self):
        settings = dict(ensemble="npt", steps=2, timestep_fs=.5, pressure_GPa=.2, sample_every=1)
        branch = dict(id="p", velocity_seed=923)
        with TemporaryDirectory() as directory:
            seed = Path(directory) / "seed.extxyz"
            write_geometry(seed, self.atoms)
            def run(steps, **restart):
                job = ("mace", self.weight, {"device": "cpu"}, seed, dict(settings, steps=steps), branch | restart)
                return samplers.md_job(job)[2]
            with patch.object(training, "build_calculator", return_value=self.calc) as build:
                complete, first = run(2), run(1)
                second = run(1, md_restart=json.loads(json.dumps(first["end"])))
                self.assertEqual(build.call_args.args[2]["task"], "efs")
        self.assertEqual(complete["termination"]["status"], "completed")
        self.assertEqual(complete["end"], second["end"])
        self.assertEqual(first["end"], second["start"])
        self.assertNotEqual(complete["start"]["cell_A"], complete["end"]["cell_A"])
        self.report("mace-npt", thermodynamics=complete["thermodynamics"], resumed=True)
