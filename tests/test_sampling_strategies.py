import unittest

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes


class HarmonicDimer(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("forces",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        displacement = atoms.positions[1] - atoms.positions[0] - [2., 0., 0.]
        spring = displacement * [2., 4., 6.]
        self.results = {"energy": .5 * float(displacement @ spring), "forces": np.array([spring, -spring])}


def dimer(offset=0.):
    atoms = Atoms("LiCl", positions=[[3., 3., 3.], [5. + offset, 3., 3.]], cell=[10, 10, 10], pbc=True)
    atoms.new_array("atom_id", np.array([1, 2]))
    return atoms


class SamplingTests(unittest.TestCase):
    def test_phonon_modes_are_mass_weighted_and_displacement_pairs_are_balanced(self):
        from matris_workflow.samplers import phonon_windows

        atoms = dimer()
        windows = phonon_windows(atoms, HarmonicDimer(), {"mode_indices": [0, 2], "amplitude_A": .05})
        self.assertEqual(len(windows), 5)
        self.assertTrue(windows[0][1]["is_reference"])
        invmass = sum(1. / atoms.get_masses())
        for pair_index, eigenvalue in enumerate((2. * invmass, 6. * invmass)):
            (minus, metadata), (plus, other) = windows[1+2*pair_index:3+2*pair_index]
            np.testing.assert_allclose(minus.positions + plus.positions, 2 * atoms.positions, atol=1e-12)
            np.testing.assert_allclose(atoms.get_masses() @ (plus.positions - atoms.positions), 0, atol=1e-12)
            np.testing.assert_allclose(np.linalg.norm(plus.positions - atoms.positions, axis=1).max(), .05)
            self.assertAlmostEqual(metadata["eigenvalue_eV_A2_amu"], eigenvalue, places=10)
            self.assertAlmostEqual(other["eigenvalue_eV_A2_amu"], eigenvalue, places=10)

    def test_periodic_recipe_preserves_phonon_pairs_with_a_three_label_budget(self):
        from matris_workflow.recipes import get_recipe
        from matris_workflow.samplers import phonon_windows

        recipe = get_recipe("periodic")
        windows = phonon_windows(dimer(), HarmonicDimer(), {"mode_indices": [0, 1]})
        frames = {}
        rows = []
        for i, (atoms, metadata) in enumerate(windows):
            key = f"sample-{i}"
            frames[key] = atoms
            rows.append(dict(metadata, id=key, branch="s", recipe="LiCl", network="s", window=i))
        result = recipe.select(rows, frames, [], 3)
        self.assertEqual(len(result["frames"]), 3)
        self.assertEqual(len(result["pairs"]), 2)
        displaced = [r for r in result["frames"] if "mode_index" in r]
        self.assertEqual({r["sign"] for r in displaced}, {-1, 1})
        self.assertEqual(len({r["mode_index"] for r in displaced}), 1)

    def test_md_resume_preserves_positions_and_momenta(self):
        from matris_workflow.samplers import md_windows

        settings = {"steps": 4, "sample_every": 2, "timestep_fs": .5, "temperature_K": 220.}
        all_frames, endpoints = md_windows(dimer(), HarmonicDimer(), settings, velocity_seed=12)
        first, half = md_windows(dimer(), HarmonicDimer(), dict(settings, steps=2), velocity_seed=12)
        second, joined = md_windows(dimer(), HarmonicDimer(), dict(settings, steps=2), initial=half["end"])
        self.assertEqual([row["md_step"] for _, row in first + second], [2, 4])
        self.assertEqual(half["end"], joined["start"])
        for name in ("positions_A", "momenta"):
            np.testing.assert_allclose(endpoints["end"][name], joined["end"][name], atol=1e-12)
        np.testing.assert_allclose(second[-1][0].positions, all_frames[-1][0].positions)
        _, different = md_windows(dimer(), HarmonicDimer(), dict(settings, steps=2), velocity_seed=13)
        self.assertNotEqual(half["start"]["momenta"], different["start"]["momenta"])

    def test_iterative_settings_require_distinct_seeds_and_multiple_fixed_intervals(self):
        from matris_workflow.samplers import md_trajectory_settings

        settings = {"steps": 4, "sample_every": 2, "rounds": 2}
        md_trajectory_settings("iterative_md", settings, [{"velocity_seed": 8}])
        md_trajectory_settings("iterative_md", settings, [{"velocity_seed": 8}, {"velocity_seed": 9}])
        with self.assertRaisesRegex(ValueError, "distinct unsigned"):
            md_trajectory_settings("iterative_md", settings, [{"velocity_seed": 8}, {"velocity_seed": 8}])
        with self.assertRaisesRegex(ValueError, "at least two"):
            md_trajectory_settings("iterative_md", dict(settings, rounds=1), [{"velocity_seed": 8}])

    def test_multihead_assigns_both_datasets_and_rejects_cross_head_pairs(self):
        from matris_workflow import training

        plan = training.options("mace", {"strategy": "multihead_replay", "replay_head": "source"})
        self.assertEqual(plan["replay_head"], "source")
        pairs = [{"anchor": "t1", "target": "t2"}, {"anchor": "r1", "target": "r2"}]
        assignment = training.assign_heads("target", "source", ["t1", "t2"], ["r1", "r2"], pairs)
        self.assertEqual(assignment["frames"], {"t1": "target", "t2": "target", "r1": "source", "r2": "source"})
        self.assertEqual(assignment["energy_pairs"], {"target": 1, "source": 1})
        with self.assertRaisesRegex(ValueError, "energy pair"):
            training.assign_heads("target", "source", ["t1"], ["r1"], [{"anchor": "t1", "target": "r1"}])
        with self.assertRaisesRegex(ValueError, "distinct"):
            training.assign_heads("target", "target", ["t1"], ["r1"], [])
        with self.assertRaisesRegex(ValueError, "MACE"):
            training.options("matris", {"strategy": "multihead_replay", "replay_head": "source"})
