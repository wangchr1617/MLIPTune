import unittest

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from test_sampling_strategies import HarmonicDimer, dimer


class ThresholdCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, energy=0., force=0.):
        super().__init__()
        self.energy = energy
        self.force = force
        self.hits = 0

    def calculate(self, atoms=None, properties=("forces",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.hits += 1
        self.results = {
            "energy": self.energy if self.hits >= 4 else 0.,
            "forces": np.full((len(atoms), 3), self.force if self.hits >= 4 else 0.),
        }


class SamplingV040Tests(unittest.TestCase):
    def test_langevin_restart_preserves_stochastic_state(self):
        from matris_workflow.samplers import md_windows

        settings = dict(steps=6, sample_every=3, ensemble="nvt", friction_fs_inv=.015)
        _, whole = md_windows(dimer(), HarmonicDimer(), settings, velocity_seed=25)
        _, first = md_windows(dimer(), HarmonicDimer(), dict(settings, steps=3), velocity_seed=25)
        _, second = md_windows(dimer(), HarmonicDimer(), dict(settings, steps=3), initial=first["end"])
        _, other = md_windows(dimer(), HarmonicDimer(), settings, velocity_seed=26)
        self.assertEqual(whole["integrator"], "langevin_nvt")
        self.assertEqual(first["end"], second["start"])
        self.assertEqual(whole["end"], second["end"])
        self.assertNotEqual(whole["end"]["positions_A"], other["end"]["positions_A"])
        self.assertEqual(whole["termination"]["status"], "completed")

    def test_force_and_energy_stops_keep_last_safe_off_stride_step(self):
        from matris_workflow.samplers import md_windows

        for calculator, reason in ((ThresholdCalculator(force=300), "force_limit"),
                                   (ThresholdCalculator(energy=300), "energy_change_limit"),
                                   (ThresholdCalculator(force=np.nan), "nonfinite_forces"),
                                   (ThresholdCalculator(energy=np.inf), "nonfinite_energy")):
            with self.subTest(reason=reason):
                frames, trace = md_windows(dimer(), calculator, dict(steps=6, sample_every=5),
                                           velocity_seed=24)
                self.assertEqual(trace["termination"]["reason"], reason)
                self.assertEqual(trace["termination"]["step"], 3)
                self.assertEqual(trace["termination"]["last_safe_step"], 2)
                self.assertEqual([metadata["md_step"] for _, metadata in frames], [2])
                np.testing.assert_array_equal(frames[-1][0].positions, trace["end"]["positions_A"])

    def test_too_close_periodic_atoms_are_rejected_before_model_evaluation(self):
        from matris_workflow.samplers import md_windows

        atoms = dimer()
        atoms.positions[:, 0] = [.1, 9.7]
        calc = ThresholdCalculator()
        frames, trace = md_windows(atoms, calc, dict(steps=3), velocity_seed=1)
        self.assertEqual(frames, [])
        self.assertIsNone(trace["end"])
        self.assertEqual(trace["termination"]["reason"], "minimum_distance")
        self.assertEqual(trace["termination"]["step"], 0)
        self.assertEqual(calc.hits, 0)

    def test_new_contact_during_md_is_never_sent_to_calculator(self):
        from matris_workflow.samplers import md_windows

        atoms = dimer()
        atoms.positions[1, 0] = 4.0
        initial = dict(positions_A=atoms.positions.tolist(), momenta=[[26., 0., 0.], [0., 0., 0.]], step=7)
        calc = ThresholdCalculator()
        frames, trace = md_windows(atoms, calc, dict(steps=3), initial=initial)
        self.assertEqual(frames, [])
        self.assertEqual(trace["end"], initial)
        self.assertEqual(trace["termination"]["reason"], "minimum_distance")
        self.assertEqual(trace["termination"]["step"], 8)
        self.assertEqual(calc.hits, 1)

    def test_periodic_descriptor_is_invariant_to_geometry_representation(self):
        from matris_workflow.recipes.periodic import radial_features

        atoms = dimer()
        equivalent = atoms.copy()
        equivalent.translate([.2, -1.4, .7])
        equivalent.rotate(61., (1., 2., 3.), rotate_cell=True)
        equivalent.positions[1] += equivalent.cell[0] - equivalent.cell[1]
        equivalent = equivalent[[1, 0]]
        changed = dimer(.35)
        features, spec = radial_features([atoms, equivalent, changed])
        np.testing.assert_allclose(features[0], features[1], atol=1e-12)
        self.assertGreater(np.linalg.norm(features[0] - features[2]), .01)
        self.assertEqual(spec["name"], "species_pair_radial")
        self.assertEqual(spec["atomic_numbers"], sorted(atoms.numbers.tolist()))

    def test_periodic_selection_accepts_permutations_and_skips_incompatible_energy_pairs(self):
        from matris_workflow.recipes.periodic import select

        changed_cell = dimer(.4)[[1, 0]]
        changed_cell.cell[0, 0] += .1
        frames = {"first": dimer(), "duplicate": dimer()[[1, 0]], "other": changed_cell}
        rows = [dict(id=key, branch="crystal", network="train", recipe="LiCl", window=i, converged=True)
                for i, key in enumerate(frames)]
        report = select(rows, frames, [], 3)
        self.assertEqual(len(report["frames"]), 2)
        self.assertEqual(report["pca"]["crystal"]["descriptor"]["name"], "species_pair_radial")
        self.assertEqual(report["pairs"], [])
